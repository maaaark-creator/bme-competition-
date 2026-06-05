"""
Edge-focused lesion segmentation expert for the gated MoE system.

This expert is different from the soft_edge implicit expert:
    - soft_edge predicts center heatmap / SDM / soft boundary.
    - edge_focus predicts lesion mask logits plus an explicit narrow edge map.

The network is built from the nnU-Net plan architecture and emits two channels:
    channel 0: segmentation logits
    channel 1: edge logits
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from dynamic_network_architectures.building_blocks.helper import get_matching_convtransp
from dynamic_network_architectures.building_blocks.plain_conv_encoder import PlainConvEncoder
from dynamic_network_architectures.building_blocks.simple_conv_blocks import StackedConvBlocks
from scipy import ndimage as ndi
from torch import Tensor, nn
import torch.nn.functional as F


ArrayLike = np.ndarray | Tensor


def _import_object(import_path: str):
    module_name, object_name = import_path.rsplit(".", 1)
    return getattr(importlib.import_module(module_name), object_name)


def _resolve_plan_imports(arch_kwargs: dict, import_keys: Sequence[str]) -> dict:
    resolved = dict(arch_kwargs)
    for key in import_keys:
        if key in resolved and isinstance(resolved[key], str):
            resolved[key] = _import_object(resolved[key])
    return resolved


def _to_numpy_3d(mask: ArrayLike) -> np.ndarray:
    if isinstance(mask, Tensor):
        mask_np = mask.detach().cpu().numpy()
    else:
        mask_np = np.asarray(mask)

    if mask_np.ndim == 5:
        if mask_np.shape[0] != 1 or mask_np.shape[1] != 1:
            raise ValueError(f"Expected one mask [1,1,D,H,W], got {mask_np.shape}")
        mask_np = mask_np[0, 0]
    elif mask_np.ndim == 4:
        if mask_np.shape[0] != 1:
            raise ValueError(f"Expected one mask [1,D,H,W], got {mask_np.shape}")
        mask_np = mask_np[0]
    elif mask_np.ndim != 3:
        raise ValueError(f"Expected 3D mask, got {mask_np.shape}")
    return mask_np


def make_hard_edge_target(mask: ArrayLike, edge_width: float = 2.0, foreground_label: int | None = None) -> Tensor:
    """
    Create a narrow binary edge band [1, D, H, W] around lesion boundaries.

    edge_width is measured in voxels in the preprocessed nnU-Net space.
    """

    mask_np = _to_numpy_3d(mask)
    fg = mask_np > 0 if foreground_label is None else mask_np == foreground_label
    if not fg.any():
        return torch.zeros((1, *fg.shape), dtype=torch.float32)

    inside = ndi.distance_transform_edt(fg)
    outside = ndi.distance_transform_edt(~fg)
    abs_distance = np.where(fg, inside, outside)
    edge = (abs_distance <= edge_width).astype(np.float32)
    return torch.from_numpy(edge[None])


def make_edge_weight_map(mask: ArrayLike, edge_width: float = 3.0, edge_weight: float = 4.0) -> Tensor:
    """
    Weight map for segmentation loss: boundary voxels receive larger weights.
    """

    edge = make_hard_edge_target(mask, edge_width=edge_width)
    return 1.0 + edge * float(edge_weight)


def make_edge_focus_targets(
    mask: ArrayLike,
    edge_width: float = 2.0,
    edge_weight: float = 4.0,
    device: torch.device | str | None = None,
) -> dict[str, Tensor]:
    mask_np = _to_numpy_3d(mask)
    seg = torch.from_numpy((mask_np > 0).astype(np.float32))[None]
    edge = make_hard_edge_target(mask_np, edge_width=edge_width)
    weight = make_edge_weight_map(mask_np, edge_width=max(edge_width, 1.0), edge_weight=edge_weight)
    targets = {
        "seg": seg,
        "edge": edge,
        "edge_weight": weight,
    }
    if device is not None:
        targets = {key: value.to(device=device) for key, value in targets.items()}
    return targets


class PlanBasedEdgeFocusUNet3D(nn.Module):
    """
    nnU-Net plan-based edge-focused expert.

    The plan architecture is reused exactly, but num_classes is set to 2:
        output[:, 0:1] -> segmentation logits
        output[:, 1:2] -> edge logits
    """

    def __init__(
        self,
        plans_json: str | Path,
        configuration: str = "3d_fullres",
        in_channels: int = 1,
        deep_supervision: bool = False,
    ):
        super().__init__()
        plans_path = Path(plans_json)
        with plans_path.open("r", encoding="utf-8") as f:
            plans = json.load(f)

        config = plans["configurations"][configuration]
        architecture = config["architecture"]
        network_cls = _import_object(architecture["network_class_name"])
        arch_kwargs = _resolve_plan_imports(
            architecture["arch_kwargs"],
            architecture.get("_kw_requires_import", []),
        )

        arch_kwargs = dict(arch_kwargs)
        arch_kwargs["input_channels"] = in_channels
        arch_kwargs["num_classes"] = 2
        arch_kwargs["deep_supervision"] = deep_supervision
        self.network = network_cls(**arch_kwargs)
        self.plans_path = plans_path
        self.configuration = configuration
        self.patch_size = tuple(config["patch_size"])
        self.spacing = tuple(config["spacing"])
        self.arch_kwargs = arch_kwargs

    def forward(self, image: Tensor) -> dict[str, Tensor]:
        output = self.network(image)
        if isinstance(output, (list, tuple)):
            output = output[0]
        seg_logits = output[:, 0:1]
        edge_logits = output[:, 1:2]
        return {
            "seg_logits": seg_logits,
            "seg_prob": torch.sigmoid(seg_logits),
            "edge_logits": edge_logits,
            "edge_prob": torch.sigmoid(edge_logits),
        }


class BoundaryAttentionDecoder(nn.Module):
    """
    nnU-Net-style decoder with a BA-Net-style edge-to-seg refinement.

    The decoder first reconstructs the full-resolution feature. Then:
        feature -> edge_head -> edge attention
        feature * (1 + edge attention) -> segmentation refinement block -> seg_head
    """

    def __init__(
        self,
        encoder: PlainConvEncoder,
        n_conv_per_stage: Sequence[int],
        nonlin_first: bool = False,
        attention_scale: float = 1.0,
        multiscale_edge: bool = False,
    ):
        super().__init__()
        self.encoder = encoder
        self.attention_scale = attention_scale
        self.multiscale_edge = multiscale_edge
        n_stages_encoder = len(encoder.output_channels)
        if isinstance(n_conv_per_stage, int):
            n_conv_per_stage = [n_conv_per_stage] * (n_stages_encoder - 1)
        if len(n_conv_per_stage) != n_stages_encoder - 1:
            raise ValueError("n_conv_per_stage must have n_stages - 1 entries")

        transpconv_op = get_matching_convtransp(conv_op=encoder.conv_op)
        stages = []
        transpconvs = []
        for s in range(1, n_stages_encoder):
            input_features_below = encoder.output_channels[-s]
            input_features_skip = encoder.output_channels[-(s + 1)]
            stride_for_transpconv = encoder.strides[-s]
            transpconvs.append(
                transpconv_op(
                    input_features_below,
                    input_features_skip,
                    stride_for_transpconv,
                    stride_for_transpconv,
                    bias=encoder.conv_bias,
                )
            )
            stages.append(
                StackedConvBlocks(
                    n_conv_per_stage[s - 1],
                    encoder.conv_op,
                    2 * input_features_skip,
                    input_features_skip,
                    encoder.kernel_sizes[-(s + 1)],
                    1,
                    encoder.conv_bias,
                    encoder.norm_op,
                    encoder.norm_op_kwargs,
                    encoder.dropout_op,
                    encoder.dropout_op_kwargs,
                    encoder.nonlin,
                    encoder.nonlin_kwargs,
                    nonlin_first,
                )
            )

        final_channels = encoder.output_channels[0]
        self.stages = nn.ModuleList(stages)
        self.transpconvs = nn.ModuleList(transpconvs)
        self.edge_head = encoder.conv_op(final_channels, 1, 1, 1, 0, bias=True)
        if multiscale_edge:
            self.edge_context = nn.Sequential(
                nn.AvgPool3d(kernel_size=2, stride=2, ceil_mode=True),
                StackedConvBlocks(
                    1,
                    encoder.conv_op,
                    final_channels,
                    final_channels,
                    encoder.kernel_sizes[0],
                    1,
                    encoder.conv_bias,
                    encoder.norm_op,
                    encoder.norm_op_kwargs,
                    encoder.dropout_op,
                    encoder.dropout_op_kwargs,
                    encoder.nonlin,
                    encoder.nonlin_kwargs,
                    nonlin_first,
                ),
                encoder.conv_op(final_channels, 1, 1, 1, 0, bias=True),
            )
        else:
            self.edge_context = None
        self.seg_pre_head = encoder.conv_op(final_channels, 1, 1, 1, 0, bias=True)
        self.seg_refine = StackedConvBlocks(
            1,
            encoder.conv_op,
            final_channels,
            final_channels,
            encoder.kernel_sizes[0],
            1,
            encoder.conv_bias,
            encoder.norm_op,
            encoder.norm_op_kwargs,
            encoder.dropout_op,
            encoder.dropout_op_kwargs,
            encoder.nonlin,
            encoder.nonlin_kwargs,
            nonlin_first,
        )
        self.seg_head = encoder.conv_op(final_channels, 1, 1, 1, 0, bias=True)

    def forward(self, skips: Sequence[Tensor]) -> dict[str, Tensor]:
        x = skips[-1]
        for s in range(len(self.stages)):
            x = self.transpconvs[s](x)
            skip = skips[-(s + 2)]
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
            x = torch.cat((x, skip), dim=1)
            x = self.stages[s](x)

        edge_logits = self.edge_head(x)
        if self.edge_context is not None:
            edge_context_logits = self.edge_context(x)
            edge_context_logits = F.interpolate(edge_context_logits, size=x.shape[2:], mode="trilinear", align_corners=False)
            edge_logits = edge_logits + edge_context_logits
        else:
            edge_context_logits = torch.zeros_like(edge_logits)
        edge_attention = torch.sigmoid(edge_logits)
        refined = x * (1.0 + self.attention_scale * edge_attention)
        refined = self.seg_refine(refined)
        seg_logits = self.seg_head(refined)
        seg_pre_logits = self.seg_pre_head(x)
        return {
            "seg_logits": seg_logits,
            "seg_prob": torch.sigmoid(seg_logits),
            "edge_logits": edge_logits,
            "edge_prob": edge_attention,
            "edge_context_logits": edge_context_logits,
            "seg_pre_logits": seg_pre_logits,
            "seg_pre_prob": torch.sigmoid(seg_pre_logits),
        }


class PlanBasedBoundaryAttentionUNet3D(nn.Module):
    """
    BA-Net-style boundary attention expert aligned to nnU-Net's plan.

    This is the upgraded E_edge:
        nnU-Net plan encoder/decoder
        + explicit edge branch
        + edge attention refining the final segmentation feature
    """

    def __init__(
        self,
        plans_json: str | Path,
        configuration: str = "3d_fullres",
        in_channels: int = 1,
        attention_scale: float = 1.0,
        multiscale_edge: bool = False,
    ):
        super().__init__()
        plans_path = Path(plans_json)
        with plans_path.open("r", encoding="utf-8") as f:
            plans = json.load(f)

        config = plans["configurations"][configuration]
        architecture = config["architecture"]
        arch_kwargs = _resolve_plan_imports(
            architecture["arch_kwargs"],
            architecture.get("_kw_requires_import", []),
        )
        arch_kwargs = dict(arch_kwargs)

        self.encoder = PlainConvEncoder(
            input_channels=in_channels,
            n_stages=arch_kwargs["n_stages"],
            features_per_stage=arch_kwargs["features_per_stage"],
            conv_op=arch_kwargs["conv_op"],
            kernel_sizes=arch_kwargs["kernel_sizes"],
            strides=arch_kwargs["strides"],
            n_conv_per_stage=arch_kwargs["n_conv_per_stage"],
            conv_bias=arch_kwargs.get("conv_bias", False),
            norm_op=arch_kwargs.get("norm_op"),
            norm_op_kwargs=arch_kwargs.get("norm_op_kwargs"),
            dropout_op=arch_kwargs.get("dropout_op"),
            dropout_op_kwargs=arch_kwargs.get("dropout_op_kwargs"),
            nonlin=arch_kwargs.get("nonlin"),
            nonlin_kwargs=arch_kwargs.get("nonlin_kwargs"),
            return_skips=True,
            nonlin_first=arch_kwargs.get("nonlin_first", False),
        )
        self.decoder = BoundaryAttentionDecoder(
            self.encoder,
            n_conv_per_stage=arch_kwargs["n_conv_per_stage_decoder"],
            nonlin_first=arch_kwargs.get("nonlin_first", False),
            attention_scale=attention_scale,
            multiscale_edge=multiscale_edge,
        )
        self.plans_path = plans_path
        self.configuration = configuration
        self.patch_size = tuple(config["patch_size"])
        self.spacing = tuple(config["spacing"])
        self.arch_kwargs = arch_kwargs

    def forward(self, image: Tensor) -> dict[str, Tensor]:
        skips = self.encoder(image)
        return self.decoder(skips)


class PlanBasedMultiScaleBoundaryAttentionUNet3D(PlanBasedBoundaryAttentionUNet3D):
    """Boundary attention expert with the additional multi-scale edge context head enabled."""

    def __init__(
        self,
        plans_json: str | Path,
        configuration: str = "3d_fullres",
        in_channels: int = 1,
        attention_scale: float = 1.0,
    ):
        super().__init__(
            plans_json=plans_json,
            configuration=configuration,
            in_channels=in_channels,
            attention_scale=attention_scale,
            multiscale_edge=True,
        )


def soft_dice_loss_with_logits(logits: Tensor, target: Tensor, eps: float = 1e-6) -> Tensor:
    target = target.to(device=logits.device, dtype=logits.dtype)
    prob = torch.sigmoid(logits)
    reduce_dims = tuple(range(2, logits.ndim))
    intersection = (prob * target).sum(dim=reduce_dims)
    denominator = prob.sum(dim=reduce_dims) + target.sum(dim=reduce_dims)
    dice = (2.0 * intersection + eps) / (denominator + eps)
    return 1.0 - dice.mean()


class EdgeFocusLoss(nn.Module):
    """
    Segmentation Dice + edge-weighted BCE + explicit edge BCE.
    """

    def __init__(self, dice_weight: float = 1.0, seg_bce_weight: float = 1.0, edge_bce_weight: float = 0.5):
        super().__init__()
        self.dice_weight = dice_weight
        self.seg_bce_weight = seg_bce_weight
        self.edge_bce_weight = edge_bce_weight

    def forward(self, outputs: Mapping[str, Tensor], targets: Mapping[str, Tensor]) -> Tensor:
        seg_logits = outputs["seg_logits"]
        edge_logits = outputs["edge_logits"]
        seg_target = targets["seg"].to(device=seg_logits.device, dtype=seg_logits.dtype)
        edge_target = targets["edge"].to(device=edge_logits.device, dtype=edge_logits.dtype)
        edge_weight = targets["edge_weight"].to(device=seg_logits.device, dtype=seg_logits.dtype)

        dice = soft_dice_loss_with_logits(seg_logits, seg_target)
        seg_bce = F.binary_cross_entropy_with_logits(seg_logits, seg_target, weight=edge_weight)
        edge_bce = F.binary_cross_entropy_with_logits(edge_logits, edge_target)
        loss = self.dice_weight * dice + self.seg_bce_weight * seg_bce + self.edge_bce_weight * edge_bce
        if "seg_pre_logits" in outputs:
            pre_dice = soft_dice_loss_with_logits(outputs["seg_pre_logits"], seg_target)
            loss = loss + 0.2 * pre_dice
        return loss


def _smoke_test() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    plans_json = Path(r"data/nnUNetPlans.json")
    model = PlanBasedBoundaryAttentionUNet3D(plans_json, configuration="3d_fullres").to(device).eval()

    image = torch.randn((1, 1, 32, 32, 32), device=device)
    mask = torch.zeros((32, 32, 32), dtype=torch.float32)
    mask[8:20, 10:24, 12:26] = 1
    targets = make_edge_focus_targets(mask, device=device)

    with torch.no_grad():
        outputs = model(image)
    loss = EdgeFocusLoss()(outputs, {key: value.unsqueeze(0) for key, value in targets.items()})

    print("device:", device)
    print("patch_size:", model.patch_size)
    print("spacing:", model.spacing)
    print("params:", sum(p.numel() for p in model.parameters()))
    print("output shapes:", {key: tuple(value.shape) for key, value in outputs.items()})
    print("target shapes:", {key: tuple(value.shape) for key, value in targets.items()})
    print("edge voxels:", float(targets["edge"].sum()))
    print("loss:", float(loss.detach().cpu()))


if __name__ == "__main__":
    _smoke_test()

