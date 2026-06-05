"""
Gated fusion interface for the lesion segmentation MoE.

This module does not train the individual experts. It defines the final voxel-wise
gate that combines their outputs:

    box prior + soft-edge output + normal segmentation + edge-focused segmentation
        -> GateNet softmax weights
        -> final lesion logit
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import Tensor, nn
import torch.nn.functional as F


EXPERT_ORDER = ("box", "soft", "seg", "edge")


def _match_spatial(x: Tensor, spatial_shape: tuple[int, int, int]) -> Tensor:
    if x.shape[2:] == spatial_shape:
        return x
    return F.interpolate(x, size=spatial_shape, mode="trilinear", align_corners=False)


def probability_to_logit(prob: Tensor, eps: float = 1e-4) -> Tensor:
    prob = prob.clamp(eps, 1.0 - eps)
    return torch.log(prob / (1.0 - prob))


@dataclass(frozen=True)
class ExpertLogitConfig:
    """How to convert non-segmentation expert outputs into fusion logits."""

    box_prior_scale: float = 4.0
    soft_boundary_scale: float = 2.0
    edge_seg_blend: float = 0.7


class VoxelGateNet3D(nn.Module):
    """
    Lightweight voxel-wise gate.

    Input channels should include the image and expert evidence maps. Output is
    a 4-channel softmax over [box, soft, seg, edge] for every voxel.
    """

    def __init__(self, in_channels: int, num_experts: int = 4, hidden_channels: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(hidden_channels, affine=True),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Conv3d(hidden_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(hidden_channels, affine=True),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Conv3d(hidden_channels, num_experts, kernel_size=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return torch.softmax(self.net(x), dim=1)


class ConvNormAct3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, dilation: int = 1):
        super().__init__()
        padding = dilation * (kernel_size // 2)
        self.block = nn.Sequential(
            nn.Conv3d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=padding,
                dilation=dilation,
                bias=False,
            ),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class ResidualBlock3D(nn.Module):
    def __init__(self, channels: int, dilation: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            ConvNormAct3D(channels, channels, kernel_size=3, dilation=dilation),
            nn.Conv3d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation, bias=False),
            nn.InstanceNorm3d(channels, affine=True),
        )
        self.act = nn.LeakyReLU(negative_slope=0.01, inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.act(x + self.block(x))


class MultiScaleVoxelGateNet3D(nn.Module):
    """
    Context-aware voxel-wise gate.

    The input still is image + expert evidence maps, but the gate sees both
    local detail and a downsampled context branch before producing expert weights.
    """

    def __init__(self, in_channels: int, num_experts: int = 4, hidden_channels: int = 32):
        super().__init__()
        self.stem = ConvNormAct3D(in_channels, hidden_channels)
        self.local = nn.Sequential(
            ResidualBlock3D(hidden_channels, dilation=1),
            ResidualBlock3D(hidden_channels, dilation=2),
        )
        self.context_down = nn.Sequential(
            nn.AvgPool3d(kernel_size=2, stride=2, ceil_mode=True),
            ConvNormAct3D(hidden_channels, hidden_channels),
            ResidualBlock3D(hidden_channels, dilation=1),
        )
        self.fuse = nn.Sequential(
            ConvNormAct3D(hidden_channels * 2, hidden_channels),
            nn.Conv3d(hidden_channels, num_experts, kernel_size=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        stem = self.stem(x)
        local = self.local(stem)
        context = self.context_down(stem)
        context = F.interpolate(context, size=local.shape[2:], mode="trilinear", align_corners=False)
        logits = self.fuse(torch.cat([local, context], dim=1))
        return torch.softmax(logits, dim=1)


def adapt_expert_outputs_to_logits(
    expert_outputs: Mapping[str, Mapping[str, Tensor] | Tensor],
    spatial_shape: tuple[int, int, int],
    config: ExpertLogitConfig | None = None,
) -> dict[str, Tensor]:
    """
    Convert raw expert outputs to four compatible [B,1,D,H,W] logits.

    Expected inputs:
        expert_outputs["box"] can be a tensor ROI prior or dict with "roi_prior".
        expert_outputs["soft"] may contain "signed_distance", "soft_boundary_logits",
            "occupancy_logits", or "center_heatmap_logits".
        expert_outputs["seg"] contains "seg_logits".
        expert_outputs["edge"] contains "seg_logits" and optionally "edge_logits".
    """

    cfg = config or ExpertLogitConfig()

    box_raw = expert_outputs["box"]
    box_prior = box_raw if isinstance(box_raw, Tensor) else box_raw["roi_prior"]
    box_prior = _match_spatial(box_prior.float(), spatial_shape)
    box_logit = probability_to_logit(box_prior.clamp(0.0, 1.0)) / 4.0 * cfg.box_prior_scale

    soft_raw = expert_outputs["soft"]
    if isinstance(soft_raw, Tensor):
        soft_logit = soft_raw
    elif "signed_distance" in soft_raw:
        soft_logit = soft_raw["signed_distance"] * cfg.soft_boundary_scale
    elif "soft_boundary_logits" in soft_raw:
        soft_logit = soft_raw["soft_boundary_logits"]
    elif "occupancy_logits" in soft_raw:
        soft_logit = soft_raw["occupancy_logits"]
    elif "center_heatmap_logits" in soft_raw:
        soft_logit = soft_raw["center_heatmap_logits"]
    else:
        raise KeyError("soft expert output needs signed_distance, soft_boundary_logits, occupancy_logits, or center_heatmap_logits")
    soft_logit = _match_spatial(soft_logit.float(), spatial_shape)

    seg_raw = expert_outputs["seg"]
    if isinstance(seg_raw, Tensor):
        seg_logit = seg_raw
    else:
        seg_logit = seg_raw["seg_logits"]
    seg_logit = _match_spatial(seg_logit.float(), spatial_shape)

    edge_raw = expert_outputs["edge"]
    if isinstance(edge_raw, Tensor):
        edge_logit = edge_raw
    else:
        edge_seg = edge_raw["seg_logits"]
        if "edge_logits" in edge_raw:
            edge_attention = torch.sigmoid(edge_raw["edge_logits"])
            edge_logit = edge_seg * (1.0 + cfg.edge_seg_blend * edge_attention)
        else:
            edge_logit = edge_seg
    edge_logit = _match_spatial(edge_logit.float(), spatial_shape)

    return {
        "box": box_logit,
        "soft": soft_logit,
        "seg": seg_logit,
        "edge": edge_logit,
    }


class GatedMoEFusion(nn.Module):
    """
    Final voxel-wise gated fusion module.

    The gate sees image + four expert logits + optional evidence maps, then
    produces softmax weights. The final logit is the weighted sum of expert logits
    followed by a small refinement block.
    """

    def __init__(
        self,
        image_channels: int = 1,
        extra_gate_channels: int = 0,
        hidden_channels: int = 32,
        refine: bool = True,
        gate_type: str = "multiscale",
        use_confidence_inputs: bool = True,
        expert_dropout: float = 0.1,
        calibrate_expert_logits: bool = True,
    ):
        super().__init__()
        if not 0.0 <= expert_dropout < 1.0:
            raise ValueError("expert_dropout must be in [0, 1).")
        self.use_confidence_inputs = use_confidence_inputs
        self.expert_dropout = float(expert_dropout)
        self.calibrate_expert_logits = calibrate_expert_logits
        if calibrate_expert_logits:
            self.expert_log_scale = nn.Parameter(torch.zeros(1, len(EXPERT_ORDER), 1, 1, 1))
            self.expert_logit_bias = nn.Parameter(torch.zeros(1, len(EXPERT_ORDER), 1, 1, 1))
        confidence_channels = len(EXPERT_ORDER) if use_confidence_inputs else 0
        gate_in_channels = image_channels + len(EXPERT_ORDER) + confidence_channels + extra_gate_channels
        if gate_type == "simple":
            self.gate = VoxelGateNet3D(gate_in_channels, num_experts=len(EXPERT_ORDER), hidden_channels=hidden_channels)
        elif gate_type == "multiscale":
            self.gate = MultiScaleVoxelGateNet3D(
                gate_in_channels,
                num_experts=len(EXPERT_ORDER),
                hidden_channels=hidden_channels,
            )
        else:
            raise ValueError("gate_type must be 'multiscale' or 'simple'")
        self.refine = refine
        if refine:
            self.refine_head = nn.Sequential(
                ConvNormAct3D(1 + len(EXPERT_ORDER), hidden_channels),
                ResidualBlock3D(hidden_channels, dilation=1),
                nn.Conv3d(hidden_channels, 1, kernel_size=1),
            )

    def _sample_expert_keep_mask(self, expert_stack: Tensor) -> Tensor | None:
        if not self.training or self.expert_dropout <= 0.0:
            return None

        batch_size = expert_stack.shape[0]
        keep_mask = torch.rand(
            (batch_size, len(EXPERT_ORDER), 1, 1, 1),
            device=expert_stack.device,
        ) >= self.expert_dropout
        empty_rows = keep_mask.flatten(1).sum(dim=1) == 0
        if empty_rows.any():
            forced = torch.randint(
                low=0,
                high=len(EXPERT_ORDER),
                size=(int(empty_rows.sum().item()),),
                device=expert_stack.device,
            )
            keep_mask[empty_rows] = False
            keep_mask[empty_rows, forced, 0, 0, 0] = True
        return keep_mask.to(dtype=expert_stack.dtype)

    def forward(
        self,
        image: Tensor,
        expert_logits: Mapping[str, Tensor],
        extra_gate_inputs: Tensor | None = None,
    ) -> dict[str, Tensor]:
        spatial_shape = image.shape[2:]
        logits = [_match_spatial(expert_logits[name].float(), spatial_shape) for name in EXPERT_ORDER]
        raw_expert_stack = torch.cat(logits, dim=1).clamp(-20.0, 20.0)
        if self.calibrate_expert_logits:
            scale = torch.exp(self.expert_log_scale).clamp(0.1, 10.0)
            expert_stack = raw_expert_stack * scale + self.expert_logit_bias
        else:
            expert_stack = raw_expert_stack

        expert_keep_mask = self._sample_expert_keep_mask(expert_stack)
        if expert_keep_mask is None:
            gated_expert_stack = expert_stack
        else:
            gated_expert_stack = expert_stack * expert_keep_mask

        gate_inputs = [image.float(), gated_expert_stack]
        if self.use_confidence_inputs:
            gate_inputs.append(torch.abs(torch.sigmoid(gated_expert_stack) - 0.5) * 2.0)
        if extra_gate_inputs is not None:
            gate_inputs.append(_match_spatial(extra_gate_inputs.float(), spatial_shape))
        gate_input = torch.cat(gate_inputs, dim=1)

        gate_weights = self.gate(gate_input)
        if expert_keep_mask is not None:
            gate_weights = gate_weights * expert_keep_mask
            gate_weights = gate_weights / gate_weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        fused_logit = (gate_weights * gated_expert_stack).sum(dim=1, keepdim=True)
        if self.refine:
            fused_logit = fused_logit + self.refine_head(torch.cat([fused_logit, gated_expert_stack], dim=1))

        outputs = {
            "final_logit": fused_logit,
            "final_prob": torch.sigmoid(fused_logit),
            "gate_weights": gate_weights,
            "expert_stack": expert_stack,
            "raw_expert_stack": raw_expert_stack,
            "gate_input": gate_input,
        }
        if expert_keep_mask is not None:
            outputs["expert_keep_mask"] = expert_keep_mask
        return outputs


def gated_moe_loss(outputs: Mapping[str, Tensor], target: Tensor, eps: float = 1e-6) -> Tensor:
    """Binary Dice + BCE for final MoE output."""

    logits = outputs["final_logit"]
    target = target.to(device=logits.device, dtype=logits.dtype)
    prob = torch.sigmoid(logits)
    reduce_dims = tuple(range(2, logits.ndim))
    intersection = (prob * target).sum(dim=reduce_dims)
    denominator = prob.sum(dim=reduce_dims) + target.sum(dim=reduce_dims)
    dice_loss = 1.0 - ((2.0 * intersection + eps) / (denominator + eps)).mean()
    bce_loss = F.binary_cross_entropy_with_logits(logits, target)
    return dice_loss + bce_loss


def _smoke_test() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image = torch.randn((2, 1, 32, 32, 32), device=device)
    target = torch.zeros((2, 1, 32, 32, 32), device=device)
    target[:, :, 8:20, 10:24, 12:26] = 1
    expert_outputs = {
        "box": {"roi_prior": target * 0.8},
        "soft": {"soft_boundary_logits": torch.randn_like(target)},
        "seg": {"seg_logits": torch.randn_like(target)},
        "edge": {"seg_logits": torch.randn_like(target), "edge_logits": torch.randn_like(target)},
    }
    expert_logits = adapt_expert_outputs_to_logits(expert_outputs, spatial_shape=image.shape[2:])
    model = GatedMoEFusion(image_channels=1, expert_dropout=0.25).to(device)
    model.train()
    outputs = model(image, expert_logits)
    loss = gated_moe_loss(outputs, target)
    print("device:", device)
    print("expert logits:", {key: tuple(value.shape) for key, value in expert_logits.items()})
    print("final_logit:", tuple(outputs["final_logit"].shape))
    print("gate_weights:", tuple(outputs["gate_weights"].shape))
    print("gate weight sum min/max:", float(outputs["gate_weights"].sum(dim=1).min()), float(outputs["gate_weights"].sum(dim=1).max()))
    print("expert keep mask:", tuple(outputs["expert_keep_mask"].shape), outputs["expert_keep_mask"].flatten(2).squeeze(-1).detach().cpu().tolist())
    print("loss:", float(loss.detach().cpu()))


if __name__ == "__main__":
    _smoke_test()
