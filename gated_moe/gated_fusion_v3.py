from __future__ import annotations

from typing import Mapping

import torch
from torch import Tensor, nn
import torch.nn.functional as F


RESIDUAL_GATE_NAMES = ("seg", "edge", "soft", "box", "refine")


def match_spatial(x: Tensor, spatial_shape: tuple[int, int, int]) -> Tensor:
    if x.shape[2:] == spatial_shape:
        return x
    return F.interpolate(x, size=spatial_shape, mode="trilinear", align_corners=False)


def probability_to_logit(prob: Tensor, eps: float = 1e-4) -> Tensor:
    prob = prob.clamp(eps, 1.0 - eps)
    return torch.log(prob / (1.0 - prob))


class ConvNormAct3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dilation: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=dilation, dilation=dilation, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class ResidualBlock3D(nn.Module):
    def __init__(self, channels: int, dilation: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            ConvNormAct3D(channels, channels, dilation=dilation),
            nn.Conv3d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation, bias=False),
            nn.InstanceNorm3d(channels, affine=True),
        )
        self.act = nn.LeakyReLU(negative_slope=0.01, inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.act(x + self.block(x))


class DualBaseGatedFusion3D(nn.Module):
    """
    Dual-base gated fusion for colorectal lesion MoE.

    v2 kept edge_correction as the fixed base. This v3 branch learns a voxel-wise
    base blend between normal segmentation and edge correction, then applies
    gated residual evidence from normal, edge, soft INR, box ROI prior, and a
    learned refine path.
    """

    def __init__(
        self,
        image_channels: int = 1,
        hidden_channels: int = 32,
        soft_sdf_scale: float = 4.0,
        soft_occupancy_weight: float = 0.30,
        soft_adapter_delta_scale: float = 1.0,
        box_logit_scale: float = 0.25,
        logit_clip: float = 8.0,
        delta_clip: float = 6.0,
        box_delta_clip: float = 2.0,
        refine_delta_scale: float = 1.5,
        correction_dropout: float = 0.0,
    ):
        super().__init__()
        if not 0.0 <= correction_dropout < 1.0:
            raise ValueError("correction_dropout must be in [0, 1).")

        self.soft_sdf_scale = float(soft_sdf_scale)
        self.soft_occupancy_weight = float(soft_occupancy_weight)
        self.soft_adapter_delta_scale = float(soft_adapter_delta_scale)
        self.box_logit_scale = float(box_logit_scale)
        self.logit_clip = float(logit_clip)
        self.delta_clip = float(delta_clip)
        self.box_delta_clip = float(box_delta_clip)
        self.refine_delta_scale = float(refine_delta_scale)
        self.correction_dropout = float(correction_dropout)

        self.edge_log_scale = nn.Parameter(torch.zeros(1, 1, 1, 1, 1))
        self.edge_logit_bias = nn.Parameter(torch.zeros(1, 1, 1, 1, 1))
        self.normal_log_scale = nn.Parameter(torch.zeros(1, 1, 1, 1, 1))
        self.normal_logit_bias = nn.Parameter(torch.zeros(1, 1, 1, 1, 1))
        self.soft_occ_log_scale = nn.Parameter(torch.zeros(1, 1, 1, 1, 1))
        self.soft_occ_logit_bias = nn.Parameter(torch.zeros(1, 1, 1, 1, 1))
        self.path_log_scales = nn.Parameter(torch.zeros(1, len(RESIDUAL_GATE_NAMES), 1, 1, 1))

        base_channels = max(hidden_channels // 2, 12)
        base_selector_in_channels = image_channels + 10
        self.base_selector = nn.Sequential(
            ConvNormAct3D(base_selector_in_channels, base_channels),
            ResidualBlock3D(base_channels, dilation=1),
            nn.Conv3d(base_channels, 1, kernel_size=1),
        )

        soft_adapter_in_channels = image_channels + 6
        self.soft_adapter = nn.Sequential(
            ConvNormAct3D(soft_adapter_in_channels, base_channels),
            ResidualBlock3D(base_channels, dilation=1),
            nn.Conv3d(base_channels, 1, kernel_size=1),
        )

        fusion_in_channels = image_channels + 20
        self.encoder = nn.Sequential(
            ConvNormAct3D(fusion_in_channels, hidden_channels),
            ResidualBlock3D(hidden_channels, dilation=1),
            ResidualBlock3D(hidden_channels, dilation=2),
            ResidualBlock3D(hidden_channels, dilation=3),
            ConvNormAct3D(hidden_channels, hidden_channels),
        )
        self.context = nn.Sequential(
            nn.AvgPool3d(kernel_size=2, stride=2, ceil_mode=True),
            ConvNormAct3D(hidden_channels, hidden_channels),
            ResidualBlock3D(hidden_channels, dilation=1),
        )
        self.gate_head = nn.Conv3d(hidden_channels * 2, len(RESIDUAL_GATE_NAMES), kernel_size=1)
        self.refine_head = nn.Conv3d(hidden_channels * 2, 1, kernel_size=1)
        self._init_heads()

    def _init_heads(self) -> None:
        nn.init.zeros_(self.base_selector[-1].weight)
        self.base_selector[-1].bias.data.fill_(0.2)
        nn.init.zeros_(self.soft_adapter[-1].weight)
        nn.init.zeros_(self.soft_adapter[-1].bias)
        nn.init.zeros_(self.gate_head.weight)
        self.gate_head.bias.data.copy_(torch.tensor([-3.0, -3.0, -3.2, -4.2, -3.2], dtype=self.gate_head.bias.dtype))
        nn.init.zeros_(self.refine_head.weight)
        nn.init.zeros_(self.refine_head.bias)

    def _calibrate(self, logits: Tensor, log_scale: Tensor, bias: Tensor) -> Tensor:
        scale = torch.exp(log_scale).clamp(0.25, 4.0)
        return (logits.clamp(-self.logit_clip, self.logit_clip) * scale + bias).clamp(-self.logit_clip, self.logit_clip)

    def _sample_gate_keep_mask(self, gates: Tensor) -> Tensor | None:
        if not self.training or self.correction_dropout <= 0.0:
            return None
        keep = torch.rand((gates.shape[0], gates.shape[1], 1, 1, 1), device=gates.device) >= self.correction_dropout
        return keep.to(dtype=gates.dtype)

    def forward(self, image: Tensor, evidence: Mapping[str, Tensor]) -> dict[str, Tensor]:
        spatial_shape = tuple(int(v) for v in image.shape[2:])

        raw_edge_logit = match_spatial(evidence["edge_logit"].float(), spatial_shape)
        raw_normal_logit = match_spatial(evidence["normal_logit"].float(), spatial_shape)
        soft_sdf = match_spatial(evidence["soft_sdf"].float(), spatial_shape).clamp(-1.0, 1.0)
        raw_soft_boundary_logit = match_spatial(evidence["soft_boundary_logit"].float(), spatial_shape)
        raw_soft_occupancy_logit = match_spatial(evidence["soft_occupancy_logit"].float(), spatial_shape)
        raw_edge_boundary_logit = match_spatial(evidence["edge_boundary_logit"].float(), spatial_shape)
        box_prior = match_spatial(evidence["box_prior"].float(), spatial_shape).clamp(0.0, 1.0)

        edge_logit = self._calibrate(raw_edge_logit, self.edge_log_scale, self.edge_logit_bias)
        normal_logit = self._calibrate(raw_normal_logit, self.normal_log_scale, self.normal_logit_bias)
        soft_occupancy_logit = self._calibrate(raw_soft_occupancy_logit, self.soft_occ_log_scale, self.soft_occ_logit_bias)
        soft_boundary_logit = raw_soft_boundary_logit.clamp(-self.logit_clip, self.logit_clip)
        edge_boundary_logit = raw_edge_boundary_logit.clamp(-self.logit_clip, self.logit_clip)

        edge_prob = torch.sigmoid(edge_logit)
        normal_prob = torch.sigmoid(normal_logit)
        soft_sdf_logit = (soft_sdf * self.soft_sdf_scale).clamp(-self.logit_clip, self.logit_clip)
        soft_occupancy_prob = torch.sigmoid(soft_occupancy_logit)
        soft_boundary_prob = torch.sigmoid(soft_boundary_logit)
        edge_boundary_prob = torch.sigmoid(edge_boundary_logit)
        box_logit = (probability_to_logit(box_prior) * self.box_logit_scale).clamp(-self.logit_clip, self.logit_clip)
        box_prob = torch.sigmoid(box_logit)

        normal_edge_disagreement = torch.abs(normal_prob - edge_prob)
        base_selector_input = torch.cat(
            [
                image.float(),
                edge_logit / self.logit_clip,
                normal_logit / self.logit_clip,
                edge_prob,
                normal_prob,
                edge_boundary_prob,
                soft_sdf,
                soft_occupancy_prob,
                soft_boundary_prob,
                box_prior,
                normal_edge_disagreement,
            ],
            dim=1,
        )
        base_alpha = torch.sigmoid(self.base_selector(base_selector_input))
        base_logit = (base_alpha * normal_logit + (1.0 - base_alpha) * edge_logit).clamp(-self.logit_clip, self.logit_clip)
        base_prob = torch.sigmoid(base_logit)

        soft_adapter_input = torch.cat(
            [
                image.float(),
                soft_sdf,
                soft_sdf_logit / self.logit_clip,
                soft_occupancy_logit / self.logit_clip,
                soft_boundary_logit / self.logit_clip,
                soft_occupancy_prob,
                soft_boundary_prob,
            ],
            dim=1,
        )
        soft_adapter_delta = self.soft_adapter_delta_scale * torch.tanh(self.soft_adapter(soft_adapter_input))
        soft_logit = (
            (1.0 - self.soft_occupancy_weight) * soft_sdf_logit
            + self.soft_occupancy_weight * soft_occupancy_logit
            + soft_adapter_delta
        ).clamp(-self.logit_clip, self.logit_clip)
        soft_prob = torch.sigmoid(soft_logit)

        fusion_input = torch.cat(
            [
                image.float(),
                edge_logit / self.logit_clip,
                normal_logit / self.logit_clip,
                base_logit / self.logit_clip,
                soft_logit / self.logit_clip,
                box_logit / self.logit_clip,
                edge_prob,
                normal_prob,
                base_prob,
                soft_prob,
                box_prior,
                box_prob,
                soft_boundary_prob,
                soft_occupancy_prob,
                edge_boundary_prob,
                normal_edge_disagreement,
                torch.abs(soft_prob - base_prob),
                torch.abs(box_prob - base_prob),
                torch.abs(normal_prob - base_prob),
                torch.abs(edge_prob - base_prob),
                base_alpha,
            ],
            dim=1,
        )
        local = self.encoder(fusion_input)
        context = self.context(local)
        context = F.interpolate(context, size=local.shape[2:], mode="trilinear", align_corners=False)
        features = torch.cat([local, context], dim=1)

        gate_logits = self.gate_head(features)
        gates = torch.sigmoid(gate_logits)
        keep_mask = self._sample_gate_keep_mask(gates)
        if keep_mask is not None:
            gates = gates * keep_mask

        path_scales = torch.exp(self.path_log_scales).clamp(0.05, 2.0)
        seg_delta = (normal_logit - base_logit).clamp(-self.delta_clip, self.delta_clip) * path_scales[:, 0:1]
        edge_delta = (edge_logit - base_logit).clamp(-self.delta_clip, self.delta_clip) * path_scales[:, 1:2]
        soft_delta = (soft_logit - base_logit).clamp(-self.delta_clip, self.delta_clip) * path_scales[:, 2:3]
        box_delta = (box_logit - base_logit).clamp(-self.box_delta_clip, self.box_delta_clip) * path_scales[:, 3:4]
        refine_delta = self.refine_delta_scale * torch.tanh(self.refine_head(features)) * path_scales[:, 4:5]

        residual = (
            gates[:, 0:1] * seg_delta
            + gates[:, 1:2] * edge_delta
            + gates[:, 2:3] * soft_delta
            + gates[:, 3:4] * box_delta
            + gates[:, 4:5] * refine_delta
        )
        final_logit = base_logit + residual

        outputs = {
            "final_logit": final_logit,
            "final_prob": torch.sigmoid(final_logit),
            "base_logit": base_logit,
            "base_prob": base_prob,
            "base_alpha": base_alpha,
            "edge_logit": edge_logit,
            "normal_logit": normal_logit,
            "raw_edge_logit": raw_edge_logit,
            "raw_normal_logit": raw_normal_logit,
            "soft_logit": soft_logit,
            "soft_sdf_logit": soft_sdf_logit,
            "soft_occupancy_logit": soft_occupancy_logit,
            "soft_boundary_logit": soft_boundary_logit,
            "soft_adapter_delta": soft_adapter_delta,
            "box_logit": box_logit,
            "box_prior": box_prior,
            "gate_logits": gate_logits,
            "residual_gates": gates,
            "residual_logit": residual,
            "seg_delta": seg_delta,
            "edge_delta": edge_delta,
            "soft_delta": soft_delta,
            "box_delta": box_delta,
            "refine_delta": refine_delta,
            "path_scales": path_scales,
        }
        if keep_mask is not None:
            outputs["residual_keep_mask"] = keep_mask
        return outputs


def _smoke_test() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image = torch.randn((2, 1, 32, 40, 24), device=device)
    evidence = {
        "edge_logit": torch.randn_like(image),
        "normal_logit": torch.randn_like(image),
        "soft_sdf": torch.randn_like(image).tanh(),
        "soft_boundary_logit": torch.randn_like(image),
        "soft_occupancy_logit": torch.randn_like(image),
        "edge_boundary_logit": torch.randn_like(image),
        "box_prior": torch.rand_like(image),
    }
    model = DualBaseGatedFusion3D().to(device)
    outputs = model(image, evidence)
    print("final_logit:", tuple(outputs["final_logit"].shape))
    print("base_alpha_mean:", float(outputs["base_alpha"].mean().detach().cpu()))
    print("gates:", tuple(outputs["residual_gates"].shape))
    print("gate means:", outputs["residual_gates"].mean(dim=(0, 2, 3, 4)).detach().cpu().tolist())


if __name__ == "__main__":
    _smoke_test()
