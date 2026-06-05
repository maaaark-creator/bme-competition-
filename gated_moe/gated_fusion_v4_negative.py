from __future__ import annotations

from typing import Mapping

import torch
from torch import Tensor, nn
import torch.nn.functional as F


RESIDUAL_GATE_NAMES = ("seg", "soft", "box", "neg", "refine")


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


class EdgeBaseNegativeResidualFusion3D(nn.Module):
    """
    Edge-base gated residual fusion with an explicit negative-context path.

    The negative path is subtractive:

        final = edge_base + seg/soft/box/refine residuals - neg_gate * neg_delta

    This keeps the negative-context expert as false-positive suppression evidence
    instead of letting it become another ordinary mask expert.
    """

    def __init__(
        self,
        image_channels: int = 1,
        hidden_channels: int = 24,
        soft_sdf_scale: float = 4.0,
        box_logit_scale: float = 0.50,
        negative_logit_scale: float = 1.0,
        negative_presence_scale: float = 0.75,
        logit_clip: float = 8.0,
        delta_clip: float = 6.0,
        box_delta_clip: float = 3.0,
        negative_delta_clip: float = 4.0,
        refine_delta_scale: float = 1.8,
        correction_dropout: float = 0.0,
    ):
        super().__init__()
        if not 0.0 <= correction_dropout < 1.0:
            raise ValueError("correction_dropout must be in [0, 1).")
        self.soft_sdf_scale = float(soft_sdf_scale)
        self.box_logit_scale = float(box_logit_scale)
        self.negative_logit_scale = float(negative_logit_scale)
        self.negative_presence_scale = float(negative_presence_scale)
        self.logit_clip = float(logit_clip)
        self.delta_clip = float(delta_clip)
        self.box_delta_clip = float(box_delta_clip)
        self.negative_delta_clip = float(negative_delta_clip)
        self.refine_delta_scale = float(refine_delta_scale)
        self.correction_dropout = float(correction_dropout)

        self.edge_log_scale = nn.Parameter(torch.zeros(1, 1, 1, 1, 1))
        self.edge_logit_bias = nn.Parameter(torch.zeros(1, 1, 1, 1, 1))
        self.normal_log_scale = nn.Parameter(torch.zeros(1, 1, 1, 1, 1))
        self.normal_logit_bias = nn.Parameter(torch.zeros(1, 1, 1, 1, 1))
        self.negative_suppress_log_scale = nn.Parameter(torch.zeros(1, 1, 1, 1, 1))
        self.negative_suppress_logit_bias = nn.Parameter(torch.zeros(1, 1, 1, 1, 1))
        self.negative_lesion_log_scale = nn.Parameter(torch.zeros(1, 1, 1, 1, 1))
        self.negative_lesion_logit_bias = nn.Parameter(torch.zeros(1, 1, 1, 1, 1))
        self.path_log_scales = nn.Parameter(torch.zeros(1, len(RESIDUAL_GATE_NAMES), 1, 1, 1))

        in_channels = image_channels + 21
        self.encoder = nn.Sequential(
            ConvNormAct3D(in_channels, hidden_channels),
            ResidualBlock3D(hidden_channels, dilation=1),
            ResidualBlock3D(hidden_channels, dilation=2),
            ConvNormAct3D(hidden_channels, hidden_channels),
        )
        self.context = nn.Sequential(
            nn.AvgPool3d(kernel_size=2, stride=2, ceil_mode=True),
            ConvNormAct3D(hidden_channels, hidden_channels),
            ResidualBlock3D(hidden_channels, dilation=1),
        )
        self.gate_head = nn.Conv3d(hidden_channels * 2, len(RESIDUAL_GATE_NAMES), kernel_size=1)
        self.refine_head = nn.Conv3d(hidden_channels * 2, 1, kernel_size=1)
        self._init_gate_bias()

    def _init_gate_bias(self) -> None:
        nn.init.zeros_(self.gate_head.weight)
        self.gate_head.bias.data.copy_(torch.tensor([-3.0, -3.5, -4.0, -3.2, -3.0], dtype=self.gate_head.bias.dtype))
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
        edge_raw = match_spatial(evidence["edge_logit"].float(), spatial_shape)
        normal_raw = match_spatial(evidence["normal_logit"].float(), spatial_shape)
        soft_sdf = match_spatial(evidence["soft_sdf"].float(), spatial_shape).clamp(-1.0, 1.0)
        soft_boundary_logit = match_spatial(evidence["soft_boundary_logit"].float(), spatial_shape)
        soft_occupancy_logit = match_spatial(evidence["soft_occupancy_logit"].float(), spatial_shape)
        edge_boundary_logit = match_spatial(evidence["edge_boundary_logit"].float(), spatial_shape)
        box_prior = match_spatial(evidence["box_prior"].float(), spatial_shape).clamp(0.0, 1.0)
        neg_lesion_raw = match_spatial(evidence["negative_lesion_logit"].float(), spatial_shape)
        neg_suppress_raw = match_spatial(evidence["negative_suppress_logit"].float(), spatial_shape)
        neg_presence_logit = evidence["negative_presence_logit"].float().view(image.shape[0], 1, 1, 1, 1)

        edge_logit = self._calibrate(edge_raw, self.edge_log_scale, self.edge_logit_bias)
        normal_logit = self._calibrate(normal_raw, self.normal_log_scale, self.normal_logit_bias)
        neg_lesion_logit = self._calibrate(neg_lesion_raw, self.negative_lesion_log_scale, self.negative_lesion_logit_bias)
        neg_suppress_logit = self._calibrate(
            neg_suppress_raw * self.negative_logit_scale,
            self.negative_suppress_log_scale,
            self.negative_suppress_logit_bias,
        )
        soft_logit = (soft_sdf * self.soft_sdf_scale).clamp(-self.logit_clip, self.logit_clip)
        box_logit = (probability_to_logit(box_prior) * self.box_logit_scale).clamp(-self.logit_clip, self.logit_clip)

        edge_prob = torch.sigmoid(edge_logit)
        normal_prob = torch.sigmoid(normal_logit)
        soft_prob = torch.sigmoid(soft_logit)
        box_prob = torch.sigmoid(box_logit)
        neg_lesion_prob = torch.sigmoid(neg_lesion_logit)
        neg_suppress_prob = torch.sigmoid(neg_suppress_logit)
        neg_presence_prob = torch.sigmoid(neg_presence_logit).expand_as(edge_prob)
        soft_boundary_prob = torch.sigmoid(soft_boundary_logit)
        soft_occupancy_prob = torch.sigmoid(soft_occupancy_logit)
        edge_boundary_prob = torch.sigmoid(edge_boundary_logit)

        feature_input = torch.cat(
            [
                image.float(),
                edge_logit / self.logit_clip,
                normal_logit / self.logit_clip,
                soft_logit / self.logit_clip,
                box_logit / self.logit_clip,
                neg_lesion_logit / self.logit_clip,
                neg_suppress_logit / self.logit_clip,
                edge_prob,
                normal_prob,
                soft_prob,
                box_prior,
                neg_lesion_prob,
                neg_suppress_prob,
                neg_presence_prob,
                soft_boundary_prob,
                soft_occupancy_prob,
                edge_boundary_prob,
                torch.abs(normal_prob - edge_prob),
                torch.abs(soft_prob - edge_prob),
                torch.abs(box_prob - edge_prob),
                torch.abs(neg_lesion_prob - edge_prob),
                neg_suppress_prob * edge_prob,
            ],
            dim=1,
        )
        local = self.encoder(feature_input)
        context = self.context(local)
        context = F.interpolate(context, size=local.shape[2:], mode="trilinear", align_corners=False)
        features = torch.cat([local, context], dim=1)

        gate_logits = self.gate_head(features)
        gates = torch.sigmoid(gate_logits)
        keep_mask = self._sample_gate_keep_mask(gates)
        if keep_mask is not None:
            gates = gates * keep_mask

        path_scales = torch.exp(self.path_log_scales).clamp(0.05, 2.0)
        seg_delta = (normal_logit - edge_logit).clamp(-self.delta_clip, self.delta_clip) * path_scales[:, 0:1]
        soft_delta = (soft_logit - edge_logit).clamp(-self.delta_clip, self.delta_clip) * path_scales[:, 1:2]
        box_delta = (box_logit - edge_logit).clamp(-self.box_delta_clip, self.box_delta_clip) * path_scales[:, 2:3]
        absence_penalty = F.softplus(-neg_presence_logit).clamp(0.0, self.negative_delta_clip)
        neg_delta_raw = neg_suppress_logit - neg_lesion_logit + self.negative_presence_scale * absence_penalty
        neg_delta = F.relu(neg_delta_raw).clamp(0.0, self.negative_delta_clip) * path_scales[:, 3:4]
        refine_delta = self.refine_delta_scale * torch.tanh(self.refine_head(features)) * path_scales[:, 4:5]

        residual_positive = (
            gates[:, 0:1] * seg_delta
            + gates[:, 1:2] * soft_delta
            + gates[:, 2:3] * box_delta
            + gates[:, 4:5] * refine_delta
        )
        residual_negative = gates[:, 3:4] * neg_delta
        residual = residual_positive - residual_negative
        final_logit = edge_logit + residual

        outputs = {
            "final_logit": final_logit,
            "final_prob": torch.sigmoid(final_logit),
            "edge_base_logit": edge_logit,
            "normal_logit": normal_logit,
            "soft_logit": soft_logit,
            "box_logit": box_logit,
            "negative_lesion_logit": neg_lesion_logit,
            "negative_suppress_logit": neg_suppress_logit,
            "negative_presence_logit": neg_presence_logit,
            "gate_logits": gate_logits,
            "residual_gates": gates,
            "residual_logit": residual,
            "positive_residual_logit": residual_positive,
            "negative_residual_logit": residual_negative,
            "seg_delta": seg_delta,
            "soft_delta": soft_delta,
            "box_delta": box_delta,
            "neg_delta": neg_delta,
            "refine_delta": refine_delta,
            "path_scales": path_scales,
        }
        if keep_mask is not None:
            outputs["residual_keep_mask"] = keep_mask
        return outputs


def _smoke_test() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image = torch.randn((2, 1, 24, 32, 32), device=device)
    evidence = {
        "edge_logit": torch.randn_like(image),
        "normal_logit": torch.randn_like(image),
        "soft_sdf": torch.randn_like(image).tanh(),
        "soft_boundary_logit": torch.randn_like(image),
        "soft_occupancy_logit": torch.randn_like(image),
        "edge_boundary_logit": torch.randn_like(image),
        "box_prior": torch.rand_like(image),
        "negative_lesion_logit": torch.randn_like(image),
        "negative_suppress_logit": torch.randn_like(image),
        "negative_presence_logit": torch.randn((2, 1), device=device),
    }
    model = EdgeBaseNegativeResidualFusion3D().to(device)
    outputs = model(image, evidence)
    print("final_logit:", tuple(outputs["final_logit"].shape))
    print("gates:", tuple(outputs["residual_gates"].shape))
    print("gate means:", outputs["residual_gates"].mean(dim=(0, 2, 3, 4)).detach().cpu().tolist())


if __name__ == "__main__":
    _smoke_test()
