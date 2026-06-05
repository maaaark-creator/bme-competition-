"""
Boundary-correction edge expert for the gated MoE system.

This variant keeps the nnU-Net-plan encoder, but changes the edge branch into a
correction expert:
    image -> decoded features
          -> coarse segmentation logits
          -> edge logits
          -> edge-gated residual logit correction
          -> refined segmentation logits

Compared with edge_focus_expert.py, this is less like a second normal
segmentation model and more like a boundary-aware refinement model.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence

import torch
from dynamic_network_architectures.building_blocks.helper import get_matching_convtransp
from dynamic_network_architectures.building_blocks.plain_conv_encoder import PlainConvEncoder
from dynamic_network_architectures.building_blocks.simple_conv_blocks import StackedConvBlocks
from torch import Tensor, nn
import torch.nn.functional as F

from MoE.edge_focus.edge_focus_expert import _import_object, _resolve_plan_imports, soft_dice_loss_with_logits


def soft_dice_loss_from_prob(prob: Tensor, target: Tensor, eps: float = 1e-6) -> Tensor:
    target = target.to(device=prob.device, dtype=prob.dtype)
    reduce_dims = tuple(range(2, prob.ndim))
    intersection = (prob * target).sum(dim=reduce_dims)
    denominator = prob.sum(dim=reduce_dims) + target.sum(dim=reduce_dims)
    dice = (2.0 * intersection + eps) / (denominator + eps)
    return 1.0 - dice.mean()


def soft_mask_boundary_prob(mask_prob: Tensor, kernel_size: int = 3) -> Tensor:
    """Differentiable soft boundary proxy from a probability mask."""

    padding = kernel_size // 2
    max_prob = F.max_pool3d(mask_prob, kernel_size=kernel_size, stride=1, padding=padding)
    min_prob = -F.max_pool3d(-mask_prob, kernel_size=kernel_size, stride=1, padding=padding)
    return (max_prob - min_prob).clamp(0.0, 1.0)


class BoundaryCorrectionDecoder(nn.Module):
    """
    nnU-Net-style decoder with an edge-gated residual correction path.

    The coarse segmentation head remains visible during training. The final
    segmentation is coarse_logits plus a gated residual delta, so metrics can
    show whether the boundary correction is actually helping.
    """

    def __init__(
        self,
        encoder: PlainConvEncoder,
        n_conv_per_stage: Sequence[int],
        nonlin_first: bool = False,
        attention_scale: float = 1.5,
        correction_convs: int = 2,
        delta_scale: float = 2.0,
        multiscale_edge: bool = True,
    ):
        super().__init__()
        self.encoder = encoder
        self.attention_scale = float(attention_scale)
        self.delta_scale = float(delta_scale)
        self.multiscale_edge = bool(multiscale_edge)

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

        self.coarse_head = encoder.conv_op(final_channels, 1, 1, 1, 0, bias=True)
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

        correction_in_channels = final_channels + 2
        self.correction_block = StackedConvBlocks(
            correction_convs,
            encoder.conv_op,
            correction_in_channels,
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
        self.delta_head = encoder.conv_op(final_channels, 1, 1, 1, 0, bias=True)
        self.correction_gate_head = encoder.conv_op(final_channels, 1, 1, 1, 0, bias=True)

    def forward(self, skips: Sequence[Tensor]) -> dict[str, Tensor]:
        x = skips[-1]
        for s in range(len(self.stages)):
            x = self.transpconvs[s](x)
            skip = skips[-(s + 2)]
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
            x = torch.cat((x, skip), dim=1)
            x = self.stages[s](x)

        coarse_logits = self.coarse_head(x)
        edge_logits = self.edge_head(x)
        if self.edge_context is not None:
            edge_context_logits = self.edge_context(x)
            edge_context_logits = F.interpolate(edge_context_logits, size=x.shape[2:], mode="trilinear", align_corners=False)
            edge_logits = edge_logits + edge_context_logits
        else:
            edge_context_logits = torch.zeros_like(edge_logits)

        edge_prob = torch.sigmoid(edge_logits)
        coarse_prob = torch.sigmoid(coarse_logits)
        attended_features = x * (1.0 + self.attention_scale * edge_prob)
        correction_input = torch.cat((attended_features, coarse_prob, edge_prob), dim=1)
        correction_features = self.correction_block(correction_input)
        correction_gate = torch.sigmoid(self.correction_gate_head(correction_features) + edge_logits)
        delta_logits = self.delta_scale * torch.tanh(self.delta_head(correction_features))
        delta_logits = delta_logits * (0.25 + 0.75 * correction_gate)
        seg_logits = coarse_logits + delta_logits

        return {
            "seg_logits": seg_logits,
            "seg_prob": torch.sigmoid(seg_logits),
            "coarse_logits": coarse_logits,
            "coarse_prob": coarse_prob,
            "edge_logits": edge_logits,
            "edge_prob": edge_prob,
            "edge_context_logits": edge_context_logits,
            "correction_gate": correction_gate,
            "delta_logits": delta_logits,
        }


class PlanBasedBoundaryCorrectionUNet3D(nn.Module):
    """Boundary-correction expert aligned to nnU-Net's 3D plan."""

    def __init__(
        self,
        plans_json: str | Path,
        configuration: str = "3d_fullres",
        in_channels: int = 1,
        attention_scale: float = 1.5,
        correction_convs: int = 2,
        delta_scale: float = 2.0,
        multiscale_edge: bool = True,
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
        self.decoder = BoundaryCorrectionDecoder(
            self.encoder,
            n_conv_per_stage=arch_kwargs["n_conv_per_stage_decoder"],
            nonlin_first=arch_kwargs.get("nonlin_first", False),
            attention_scale=attention_scale,
            correction_convs=correction_convs,
            delta_scale=delta_scale,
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


class EdgeCorrectionLoss(nn.Module):
    """
    Boundary-aware segmentation loss for the correction expert.

    It keeps final segmentation as the main objective, but adds:
      - coarse segmentation auxiliary loss
      - edge BCE + edge Dice
      - consistency between final mask boundary and edge target
      - small non-edge delta penalty so correction stays boundary-local
    """

    def __init__(
        self,
        dice_weight: float = 1.0,
        seg_bce_weight: float = 0.8,
        edge_bce_weight: float = 0.4,
        edge_dice_weight: float = 0.7,
        coarse_weight: float = 0.35,
        boundary_consistency_weight: float = 0.15,
        correction_l1_weight: float = 0.01,
        edge_pos_weight: float = 4.0,
    ):
        super().__init__()
        self.dice_weight = float(dice_weight)
        self.seg_bce_weight = float(seg_bce_weight)
        self.edge_bce_weight = float(edge_bce_weight)
        self.edge_dice_weight = float(edge_dice_weight)
        self.coarse_weight = float(coarse_weight)
        self.boundary_consistency_weight = float(boundary_consistency_weight)
        self.correction_l1_weight = float(correction_l1_weight)
        self.edge_pos_weight = float(edge_pos_weight)

    def forward(self, outputs: Mapping[str, Tensor], targets: Mapping[str, Tensor]) -> Tensor:
        seg_logits = outputs["seg_logits"]
        edge_logits = outputs["edge_logits"]
        seg_target = targets["seg"].to(device=seg_logits.device, dtype=seg_logits.dtype)
        edge_target = targets["edge"].to(device=edge_logits.device, dtype=edge_logits.dtype)
        edge_weight = targets["edge_weight"].to(device=seg_logits.device, dtype=seg_logits.dtype)

        seg_dice = soft_dice_loss_with_logits(seg_logits, seg_target)
        seg_bce = F.binary_cross_entropy_with_logits(seg_logits, seg_target, weight=edge_weight)
        loss = self.dice_weight * seg_dice + self.seg_bce_weight * seg_bce

        if "coarse_logits" in outputs and self.coarse_weight > 0:
            coarse_logits = outputs["coarse_logits"]
            coarse_dice = soft_dice_loss_with_logits(coarse_logits, seg_target)
            coarse_bce = F.binary_cross_entropy_with_logits(coarse_logits, seg_target)
            loss = loss + self.coarse_weight * (coarse_dice + 0.5 * coarse_bce)

        if self.edge_bce_weight > 0:
            edge_loss_weight = 1.0 + self.edge_pos_weight * edge_target
            edge_bce = F.binary_cross_entropy_with_logits(edge_logits, edge_target, weight=edge_loss_weight)
            loss = loss + self.edge_bce_weight * edge_bce
        if self.edge_dice_weight > 0:
            loss = loss + self.edge_dice_weight * soft_dice_loss_with_logits(edge_logits, edge_target)

        if self.boundary_consistency_weight > 0:
            pred_boundary = soft_mask_boundary_prob(torch.sigmoid(seg_logits))
            loss = loss + self.boundary_consistency_weight * soft_dice_loss_from_prob(pred_boundary, edge_target)

        if self.correction_l1_weight > 0 and "delta_logits" in outputs:
            non_edge = (1.0 - edge_target).to(device=seg_logits.device, dtype=seg_logits.dtype)
            delta_l1 = (outputs["delta_logits"].abs() * non_edge).sum() / non_edge.sum().clamp_min(1.0)
            loss = loss + self.correction_l1_weight * delta_l1

        return loss


def _smoke_test() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    plans_json = Path(r"data/nnUNetPlans.json")
    model = PlanBasedBoundaryCorrectionUNet3D(plans_json, configuration="3d_fullres").to(device).eval()

    image = torch.randn((1, 1, 32, 32, 32), device=device)
    target = torch.zeros((1, 1, 32, 32, 32), device=device)
    target[:, :, 8:20, 10:24, 12:26] = 1
    edge = torch.zeros_like(target)
    edge[:, :, 8:20, 10:24, 12:26] = 1
    edge[:, :, 10:18, 12:22, 14:24] = 0
    targets = {"seg": target, "edge": edge, "edge_weight": 1.0 + 4.0 * edge}

    with torch.no_grad():
        outputs = model(image)
    loss = EdgeCorrectionLoss()(outputs, targets)

    print("device:", device)
    print("patch_size:", model.patch_size)
    print("spacing:", model.spacing)
    print("params:", sum(p.numel() for p in model.parameters()))
    print("output shapes:", {key: tuple(value.shape) for key, value in outputs.items()})
    print("loss:", float(loss.detach().cpu()))


if __name__ == "__main__":
    _smoke_test()

