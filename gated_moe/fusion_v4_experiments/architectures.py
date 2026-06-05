from __future__ import annotations

from typing import Mapping

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from MoE.gated_moe.fusion_v4_experiments.residual_arch import (
    EdgeBaseNegativeResidualFusion3D,
    RESIDUAL_GATE_NAMES,
    ConvNormAct3D,
    ResidualBlock3D,
    match_spatial,
    probability_to_logit,
)


class EvidenceFeatureBuilder3D(nn.Module):
    def __init__(
        self,
        soft_sdf_scale: float = 4.0,
        box_logit_scale: float = 0.50,
        negative_logit_scale: float = 1.0,
        negative_presence_scale: float = 0.75,
        logit_clip: float = 8.0,
        negative_delta_clip: float = 4.0,
    ):
        super().__init__()
        self.soft_sdf_scale = float(soft_sdf_scale)
        self.box_logit_scale = float(box_logit_scale)
        self.negative_logit_scale = float(negative_logit_scale)
        self.negative_presence_scale = float(negative_presence_scale)
        self.logit_clip = float(logit_clip)
        self.negative_delta_clip = float(negative_delta_clip)

        self.edge_log_scale = nn.Parameter(torch.zeros(1, 1, 1, 1, 1))
        self.edge_logit_bias = nn.Parameter(torch.zeros(1, 1, 1, 1, 1))
        self.normal_log_scale = nn.Parameter(torch.zeros(1, 1, 1, 1, 1))
        self.normal_logit_bias = nn.Parameter(torch.zeros(1, 1, 1, 1, 1))
        self.negative_suppress_log_scale = nn.Parameter(torch.zeros(1, 1, 1, 1, 1))
        self.negative_suppress_logit_bias = nn.Parameter(torch.zeros(1, 1, 1, 1, 1))
        self.negative_lesion_log_scale = nn.Parameter(torch.zeros(1, 1, 1, 1, 1))
        self.negative_lesion_logit_bias = nn.Parameter(torch.zeros(1, 1, 1, 1, 1))

    def _calibrate(self, logits: Tensor, log_scale: Tensor, bias: Tensor) -> Tensor:
        scale = torch.exp(log_scale).clamp(0.25, 4.0)
        return (logits.clamp(-self.logit_clip, self.logit_clip) * scale + bias).clamp(-self.logit_clip, self.logit_clip)

    def prepare_evidence(self, image: Tensor, evidence: Mapping[str, Tensor]) -> dict[str, Tensor]:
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
        absence_penalty = F.softplus(-neg_presence_logit).clamp(0.0, self.negative_delta_clip)
        neg_delta = F.relu(
            neg_suppress_logit - neg_lesion_logit + self.negative_presence_scale * absence_penalty
        ).clamp(0.0, self.negative_delta_clip)
        return {
            "feature_input": feature_input,
            "edge_logit": edge_logit,
            "normal_logit": normal_logit,
            "soft_logit": soft_logit,
            "box_logit": box_logit,
            "negative_lesion_logit": neg_lesion_logit,
            "negative_suppress_logit": neg_suppress_logit,
            "negative_presence_logit": neg_presence_logit,
            "edge_prob": edge_prob,
            "normal_prob": normal_prob,
            "soft_prob": soft_prob,
            "box_prob": box_prob,
            "negative_lesion_prob": neg_lesion_prob,
            "negative_suppress_prob": neg_suppress_prob,
            "neg_delta": neg_delta,
        }


class SoftmaxEvidenceNegativeFusion3D(EvidenceFeatureBuilder3D):
    """
    Normalized MoE fusion.

    Positive evidence is a voxel-wise softmax mixture over edge/normal/soft/box
    logits. The negative expert stays subtractive, so it cannot become another
    ordinary lesion-mask expert.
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
        negative_delta_clip: float = 4.0,
        refine_delta_scale: float = 1.2,
        correction_dropout: float = 0.0,
    ):
        super().__init__(
            soft_sdf_scale=soft_sdf_scale,
            box_logit_scale=box_logit_scale,
            negative_logit_scale=negative_logit_scale,
            negative_presence_scale=negative_presence_scale,
            logit_clip=logit_clip,
            negative_delta_clip=negative_delta_clip,
        )
        if not 0.0 <= correction_dropout < 1.0:
            raise ValueError("correction_dropout must be in [0, 1).")
        self.refine_delta_scale = float(refine_delta_scale)
        self.correction_dropout = float(correction_dropout)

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
        feature_channels = hidden_channels * 2
        self.positive_gate_head = nn.Conv3d(feature_channels, 4, kernel_size=1)
        self.negative_gate_head = nn.Conv3d(feature_channels, 1, kernel_size=1)
        self.refine_gate_head = nn.Conv3d(feature_channels, 1, kernel_size=1)
        self.refine_head = nn.Conv3d(feature_channels, 1, kernel_size=1)
        self._init_heads()

    def _init_heads(self) -> None:
        nn.init.zeros_(self.positive_gate_head.weight)
        self.positive_gate_head.bias.data.copy_(torch.tensor([0.0, 0.35, -2.0, -1.25], dtype=self.positive_gate_head.bias.dtype))
        nn.init.zeros_(self.negative_gate_head.weight)
        nn.init.constant_(self.negative_gate_head.bias, -3.2)
        nn.init.zeros_(self.refine_gate_head.weight)
        nn.init.constant_(self.refine_gate_head.bias, -3.0)
        nn.init.zeros_(self.refine_head.weight)
        nn.init.zeros_(self.refine_head.bias)

    def _features(self, feature_input: Tensor) -> Tensor:
        local = self.encoder(feature_input)
        context = self.context(local)
        context = F.interpolate(context, size=local.shape[2:], mode="trilinear", align_corners=False)
        return torch.cat([local, context], dim=1)

    def forward(self, image: Tensor, evidence: Mapping[str, Tensor]) -> dict[str, Tensor]:
        ev = self.prepare_evidence(image, evidence)
        features = self._features(ev["feature_input"])

        positive_gate_logits = self.positive_gate_head(features)
        positive_weights = torch.softmax(positive_gate_logits, dim=1)
        expert_logits = torch.cat(
            [ev["edge_logit"], ev["normal_logit"], ev["soft_logit"], ev["box_logit"]],
            dim=1,
        )
        mixture_logit = (positive_weights * expert_logits).sum(dim=1, keepdim=True)

        neg_gate = torch.sigmoid(self.negative_gate_head(features))
        refine_gate = torch.sigmoid(self.refine_gate_head(features))
        if self.training and self.correction_dropout > 0.0:
            keep = torch.rand((image.shape[0], 2, 1, 1, 1), device=image.device) >= self.correction_dropout
            neg_gate = neg_gate * keep[:, 0:1].to(dtype=neg_gate.dtype)
            refine_gate = refine_gate * keep[:, 1:2].to(dtype=refine_gate.dtype)
        refine_delta = self.refine_delta_scale * torch.tanh(self.refine_head(features))

        negative_residual = neg_gate * ev["neg_delta"]
        positive_residual = mixture_logit - ev["edge_logit"] + refine_gate * refine_delta
        residual = positive_residual - negative_residual
        final_logit = ev["edge_logit"] + residual
        gates = torch.cat(
            [
                positive_weights[:, 1:2],
                positive_weights[:, 2:3],
                positive_weights[:, 3:4],
                neg_gate,
                refine_gate,
            ],
            dim=1,
        )
        return {
            "final_logit": final_logit,
            "final_prob": torch.sigmoid(final_logit),
            "edge_base_logit": ev["edge_logit"],
            "normal_logit": ev["normal_logit"],
            "soft_logit": ev["soft_logit"],
            "box_logit": ev["box_logit"],
            "negative_lesion_logit": ev["negative_lesion_logit"],
            "negative_suppress_logit": ev["negative_suppress_logit"],
            "negative_presence_logit": ev["negative_presence_logit"],
            "gate_logits": torch.cat([positive_gate_logits[:, 1:4], self.negative_gate_head(features), self.refine_gate_head(features)], dim=1),
            "residual_gates": gates,
            "residual_logit": residual,
            "positive_residual_logit": positive_residual,
            "negative_residual_logit": negative_residual,
            "seg_delta": ev["normal_logit"] - ev["edge_logit"],
            "soft_delta": ev["soft_logit"] - ev["edge_logit"],
            "box_delta": ev["box_logit"] - ev["edge_logit"],
            "neg_delta": ev["neg_delta"],
            "refine_delta": refine_delta,
            "positive_mixture_weights": positive_weights,
        }


class ChainOfThoughtNegativeFusion3D(EvidenceFeatureBuilder3D):
    """
    Two-stage CoT-style fusion.

    Stage 1 builds a proposal from edge/normal/soft/box. Stage 2 sees that
    proposal plus negative-context evidence and learns a subtractive FP
    correction and a small boundary/logit refinement.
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
        negative_delta_clip: float = 4.0,
        refine_delta_scale: float = 1.5,
        correction_dropout: float = 0.0,
    ):
        super().__init__(
            soft_sdf_scale=soft_sdf_scale,
            box_logit_scale=box_logit_scale,
            negative_logit_scale=negative_logit_scale,
            negative_presence_scale=negative_presence_scale,
            logit_clip=logit_clip,
            negative_delta_clip=negative_delta_clip,
        )
        if not 0.0 <= correction_dropout < 1.0:
            raise ValueError("correction_dropout must be in [0, 1).")
        self.refine_delta_scale = float(refine_delta_scale)
        self.correction_dropout = float(correction_dropout)

        in_channels = image_channels + 21
        self.stage1_encoder = nn.Sequential(
            ConvNormAct3D(in_channels, hidden_channels),
            ResidualBlock3D(hidden_channels, dilation=1),
            ResidualBlock3D(hidden_channels, dilation=2),
            ConvNormAct3D(hidden_channels, hidden_channels),
        )
        self.stage1_context = nn.Sequential(
            nn.AvgPool3d(kernel_size=2, stride=2, ceil_mode=True),
            ConvNormAct3D(hidden_channels, hidden_channels),
            ResidualBlock3D(hidden_channels, dilation=1),
        )
        stage1_channels = hidden_channels * 2
        self.proposal_gate_head = nn.Conv3d(stage1_channels, 4, kernel_size=1)
        self.proposal_refine_head = nn.Conv3d(stage1_channels, 1, kernel_size=1)

        self.stage2_encoder = nn.Sequential(
            ConvNormAct3D(stage1_channels + 4, hidden_channels),
            ResidualBlock3D(hidden_channels, dilation=1),
            ResidualBlock3D(hidden_channels, dilation=2),
        )
        self.negative_gate_head = nn.Conv3d(hidden_channels, 1, kernel_size=1)
        self.refine_gate_head = nn.Conv3d(hidden_channels, 1, kernel_size=1)
        self.refine_head = nn.Conv3d(hidden_channels, 1, kernel_size=1)
        self._init_heads()

    def _init_heads(self) -> None:
        nn.init.zeros_(self.proposal_gate_head.weight)
        self.proposal_gate_head.bias.data.copy_(torch.tensor([0.0, 0.4, -2.0, -1.1], dtype=self.proposal_gate_head.bias.dtype))
        nn.init.zeros_(self.proposal_refine_head.weight)
        nn.init.zeros_(self.proposal_refine_head.bias)
        nn.init.zeros_(self.negative_gate_head.weight)
        nn.init.constant_(self.negative_gate_head.bias, -3.0)
        nn.init.zeros_(self.refine_gate_head.weight)
        nn.init.constant_(self.refine_gate_head.bias, -3.0)
        nn.init.zeros_(self.refine_head.weight)
        nn.init.zeros_(self.refine_head.bias)

    def _stage1_features(self, feature_input: Tensor) -> Tensor:
        local = self.stage1_encoder(feature_input)
        context = self.stage1_context(local)
        context = F.interpolate(context, size=local.shape[2:], mode="trilinear", align_corners=False)
        return torch.cat([local, context], dim=1)

    def forward(self, image: Tensor, evidence: Mapping[str, Tensor]) -> dict[str, Tensor]:
        ev = self.prepare_evidence(image, evidence)
        stage1_features = self._stage1_features(ev["feature_input"])

        proposal_gate_logits = self.proposal_gate_head(stage1_features)
        proposal_weights = torch.softmax(proposal_gate_logits, dim=1)
        expert_logits = torch.cat(
            [ev["edge_logit"], ev["normal_logit"], ev["soft_logit"], ev["box_logit"]],
            dim=1,
        )
        proposal_logit = (proposal_weights * expert_logits).sum(dim=1, keepdim=True)
        proposal_logit = proposal_logit + 0.5 * self.refine_delta_scale * torch.tanh(self.proposal_refine_head(stage1_features))
        proposal_prob = torch.sigmoid(proposal_logit)
        edge_prob = torch.sigmoid(ev["edge_logit"])
        neg_suppress_prob = torch.sigmoid(ev["negative_suppress_logit"])

        stage2_input = torch.cat(
            [
                stage1_features,
                proposal_logit.clamp(-self.logit_clip, self.logit_clip) / self.logit_clip,
                proposal_prob,
                torch.abs(proposal_prob - edge_prob),
                proposal_prob * neg_suppress_prob,
            ],
            dim=1,
        )
        stage2_features = self.stage2_encoder(stage2_input)
        neg_gate = torch.sigmoid(self.negative_gate_head(stage2_features))
        refine_gate = torch.sigmoid(self.refine_gate_head(stage2_features))
        if self.training and self.correction_dropout > 0.0:
            keep = torch.rand((image.shape[0], 2, 1, 1, 1), device=image.device) >= self.correction_dropout
            neg_gate = neg_gate * keep[:, 0:1].to(dtype=neg_gate.dtype)
            refine_gate = refine_gate * keep[:, 1:2].to(dtype=refine_gate.dtype)
        refine_delta = self.refine_delta_scale * torch.tanh(self.refine_head(stage2_features))

        negative_residual = neg_gate * ev["neg_delta"]
        positive_residual = proposal_logit - ev["edge_logit"] + refine_gate * refine_delta
        residual = positive_residual - negative_residual
        final_logit = ev["edge_logit"] + residual
        gates = torch.cat(
            [
                proposal_weights[:, 1:2],
                proposal_weights[:, 2:3],
                proposal_weights[:, 3:4],
                neg_gate,
                refine_gate,
            ],
            dim=1,
        )
        return {
            "final_logit": final_logit,
            "final_prob": torch.sigmoid(final_logit),
            "edge_base_logit": ev["edge_logit"],
            "normal_logit": ev["normal_logit"],
            "soft_logit": ev["soft_logit"],
            "box_logit": ev["box_logit"],
            "negative_lesion_logit": ev["negative_lesion_logit"],
            "negative_suppress_logit": ev["negative_suppress_logit"],
            "negative_presence_logit": ev["negative_presence_logit"],
            "gate_logits": torch.cat([proposal_gate_logits[:, 1:4], self.negative_gate_head(stage2_features), self.refine_gate_head(stage2_features)], dim=1),
            "residual_gates": gates,
            "residual_logit": residual,
            "positive_residual_logit": positive_residual,
            "negative_residual_logit": negative_residual,
            "seg_delta": ev["normal_logit"] - ev["edge_logit"],
            "soft_delta": ev["soft_logit"] - ev["edge_logit"],
            "box_delta": ev["box_logit"] - ev["edge_logit"],
            "neg_delta": ev["neg_delta"],
            "refine_delta": refine_delta,
            "proposal_logit": proposal_logit,
            "proposal_weights": proposal_weights,
        }


class AuditedChainOfThoughtFusion3D(EvidenceFeatureBuilder3D):
    """
    CoT v2: proposal -> false-positive audit -> boundary repair.

    The first stage is explicitly an edge-anchored lesion proposal, not the
    final answer. The second stage only audits that proposal with negative
    context and applies a bounded boundary repair. This keeps the computation
    closer to a staged reasoning chain and reduces collapse into a generic
    refine head.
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
        refine_delta_scale: float = 1.2,
        correction_dropout: float = 0.0,
    ):
        super().__init__(
            soft_sdf_scale=soft_sdf_scale,
            box_logit_scale=box_logit_scale,
            negative_logit_scale=negative_logit_scale,
            negative_presence_scale=negative_presence_scale,
            logit_clip=logit_clip,
            negative_delta_clip=negative_delta_clip,
        )
        if not 0.0 <= correction_dropout < 1.0:
            raise ValueError("correction_dropout must be in [0, 1).")
        self.delta_clip = float(delta_clip)
        self.box_delta_clip = float(box_delta_clip)
        self.refine_delta_scale = float(refine_delta_scale)
        self.correction_dropout = float(correction_dropout)
        self.path_log_scales = nn.Parameter(torch.zeros(1, len(RESIDUAL_GATE_NAMES), 1, 1, 1))

        in_channels = image_channels + 21
        self.stage1_encoder = nn.Sequential(
            ConvNormAct3D(in_channels, hidden_channels),
            ResidualBlock3D(hidden_channels, dilation=1),
            ResidualBlock3D(hidden_channels, dilation=2),
            ConvNormAct3D(hidden_channels, hidden_channels),
        )
        self.stage1_context = nn.Sequential(
            nn.AvgPool3d(kernel_size=2, stride=2, ceil_mode=True),
            ConvNormAct3D(hidden_channels, hidden_channels),
            ResidualBlock3D(hidden_channels, dilation=1),
        )
        stage1_channels = hidden_channels * 2
        self.proposal_gate_head = nn.Conv3d(stage1_channels, 4, kernel_size=1)
        self.proposal_refine_head = nn.Conv3d(stage1_channels, 1, kernel_size=1)

        stage2_extra_channels = 9
        self.stage2_encoder = nn.Sequential(
            ConvNormAct3D(stage1_channels + stage2_extra_channels, hidden_channels),
            ResidualBlock3D(hidden_channels, dilation=1),
            ResidualBlock3D(hidden_channels, dilation=2),
            ConvNormAct3D(hidden_channels, hidden_channels),
        )
        self.negative_gate_head = nn.Conv3d(hidden_channels, 1, kernel_size=1)
        self.boundary_gate_head = nn.Conv3d(hidden_channels, 1, kernel_size=1)
        self.boundary_refine_head = nn.Conv3d(hidden_channels, 1, kernel_size=1)
        self._init_heads()

    def _init_heads(self) -> None:
        nn.init.zeros_(self.proposal_gate_head.weight)
        self.proposal_gate_head.bias.data.copy_(
            torch.tensor([-2.7, -4.0, -4.2, -4.0], dtype=self.proposal_gate_head.bias.dtype)
        )
        nn.init.zeros_(self.proposal_refine_head.weight)
        nn.init.zeros_(self.proposal_refine_head.bias)
        nn.init.zeros_(self.negative_gate_head.weight)
        nn.init.constant_(self.negative_gate_head.bias, -2.4)
        nn.init.zeros_(self.boundary_gate_head.weight)
        nn.init.constant_(self.boundary_gate_head.bias, -3.2)
        nn.init.zeros_(self.boundary_refine_head.weight)
        nn.init.zeros_(self.boundary_refine_head.bias)

    def _stage1_features(self, feature_input: Tensor) -> Tensor:
        local = self.stage1_encoder(feature_input)
        context = self.stage1_context(local)
        context = F.interpolate(context, size=local.shape[2:], mode="trilinear", align_corners=False)
        return torch.cat([local, context], dim=1)

    def forward(self, image: Tensor, evidence: Mapping[str, Tensor]) -> dict[str, Tensor]:
        ev = self.prepare_evidence(image, evidence)
        stage1_features = self._stage1_features(ev["feature_input"])
        path_scales = torch.exp(self.path_log_scales).clamp(0.05, 2.0)

        proposal_gate_logits = self.proposal_gate_head(stage1_features)
        proposal_gates = torch.sigmoid(proposal_gate_logits)
        if self.training and self.correction_dropout > 0.0:
            keep = torch.rand((image.shape[0], 4, 1, 1, 1), device=image.device) >= self.correction_dropout
            proposal_gates = proposal_gates * keep.to(dtype=proposal_gates.dtype)

        seg_delta = (ev["normal_logit"] - ev["edge_logit"]).clamp(-self.delta_clip, self.delta_clip) * path_scales[:, 0:1]
        soft_delta = (ev["soft_logit"] - ev["edge_logit"]).clamp(-self.delta_clip, self.delta_clip) * path_scales[:, 1:2]
        box_delta = (ev["box_logit"] - ev["edge_logit"]).clamp(-self.box_delta_clip, self.box_delta_clip) * path_scales[:, 2:3]
        proposal_refine_delta = 0.5 * self.refine_delta_scale * torch.tanh(self.proposal_refine_head(stage1_features))

        proposal_residual = (
            proposal_gates[:, 0:1] * seg_delta
            + proposal_gates[:, 1:2] * soft_delta
            + proposal_gates[:, 2:3] * box_delta
            + proposal_gates[:, 3:4] * proposal_refine_delta
        )
        proposal_logit = ev["edge_logit"] + proposal_residual
        proposal_prob = torch.sigmoid(proposal_logit)

        uncertainty = (1.0 - 2.0 * torch.abs(proposal_prob - 0.5)).clamp(0.0, 1.0)
        proposal_edge_disagreement = torch.abs(proposal_prob - ev["edge_prob"])
        proposal_normal_disagreement = torch.abs(proposal_prob - ev["normal_prob"])
        proposal_box_disagreement = torch.abs(proposal_prob - ev["box_prob"])
        fp_overlap = proposal_prob * ev["negative_suppress_prob"]
        stage2_input = torch.cat(
            [
                stage1_features,
                proposal_logit.clamp(-self.logit_clip, self.logit_clip) / self.logit_clip,
                proposal_prob,
                uncertainty,
                proposal_edge_disagreement,
                proposal_normal_disagreement,
                proposal_box_disagreement,
                ev["negative_lesion_prob"],
                ev["negative_suppress_prob"],
                fp_overlap,
            ],
            dim=1,
        )
        stage2_features = self.stage2_encoder(stage2_input)
        neg_gate = torch.sigmoid(self.negative_gate_head(stage2_features))
        boundary_gate = torch.sigmoid(self.boundary_gate_head(stage2_features))
        if self.training and self.correction_dropout > 0.0:
            keep = torch.rand((image.shape[0], 2, 1, 1, 1), device=image.device) >= self.correction_dropout
            neg_gate = neg_gate * keep[:, 0:1].to(dtype=neg_gate.dtype)
            boundary_gate = boundary_gate * keep[:, 1:2].to(dtype=boundary_gate.dtype)

        audit_delta = ev["neg_delta"] * (0.35 + 0.65 * proposal_prob) * path_scales[:, 3:4]
        boundary_mask = (uncertainty + 0.5 * proposal_edge_disagreement).clamp(0.0, 1.0)
        refine_delta = (
            self.refine_delta_scale
            * torch.tanh(self.boundary_refine_head(stage2_features))
            * boundary_mask
            * path_scales[:, 4:5]
        )

        negative_residual = neg_gate * audit_delta
        positive_residual = proposal_residual + boundary_gate * refine_delta
        residual = positive_residual - negative_residual
        final_logit = ev["edge_logit"] + residual
        gates = torch.cat(
            [
                proposal_gates[:, 0:1],
                proposal_gates[:, 1:2],
                proposal_gates[:, 2:3],
                neg_gate,
                boundary_gate,
            ],
            dim=1,
        )
        return {
            "final_logit": final_logit,
            "final_prob": torch.sigmoid(final_logit),
            "edge_base_logit": ev["edge_logit"],
            "normal_logit": ev["normal_logit"],
            "soft_logit": ev["soft_logit"],
            "box_logit": ev["box_logit"],
            "negative_lesion_logit": ev["negative_lesion_logit"],
            "negative_suppress_logit": ev["negative_suppress_logit"],
            "negative_presence_logit": ev["negative_presence_logit"],
            "gate_logits": torch.cat(
                [proposal_gate_logits[:, 0:3], self.negative_gate_head(stage2_features), self.boundary_gate_head(stage2_features)],
                dim=1,
            ),
            "residual_gates": gates,
            "residual_logit": residual,
            "positive_residual_logit": positive_residual,
            "negative_residual_logit": negative_residual,
            "seg_delta": seg_delta,
            "soft_delta": soft_delta,
            "box_delta": box_delta,
            "neg_delta": audit_delta,
            "refine_delta": refine_delta,
            "proposal_logit": proposal_logit,
            "proposal_prob": proposal_prob,
            "proposal_residual_logit": proposal_residual,
            "proposal_gates": proposal_gates,
            "boundary_mask": boundary_mask,
            "path_scales": path_scales,
        }


class ResidualChainOfThoughtFusion3D(EdgeBaseNegativeResidualFusion3D):
    """
    Residual-shaped CoT fusion.

    This keeps the effective computation close to the best residual v4 model,
    but exposes it as a three-step reasoning chain:

        proposal = edge base + positive expert residuals
        audited  = proposal - negative-context audit
        final    = audited + bounded boundary polish

    The intermediate proposal/audited logits make the model more defensible as
    a CoT-style staged reasoning system instead of only a generic gate.
    """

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

        proposal_residual = gates[:, 0:1] * seg_delta + gates[:, 1:2] * soft_delta + gates[:, 2:3] * box_delta
        proposal_logit = edge_logit + proposal_residual
        proposal_prob = torch.sigmoid(proposal_logit)

        audit_mask = (0.35 + 0.65 * proposal_prob).clamp(0.35, 1.0)
        negative_residual = gates[:, 3:4] * neg_delta * audit_mask
        audited_logit = proposal_logit - negative_residual
        audited_prob = torch.sigmoid(audited_logit)

        uncertainty = (1.0 - 2.0 * torch.abs(audited_prob - 0.5)).clamp(0.0, 1.0)
        boundary_disagreement = torch.abs(audited_prob - edge_prob)
        boundary_mask = (uncertainty + 0.5 * boundary_disagreement).clamp(0.0, 1.0)
        refine_delta = self.refine_delta_scale * torch.tanh(self.refine_head(features)) * boundary_mask * path_scales[:, 4:5]
        positive_refine = gates[:, 4:5] * refine_delta

        residual = proposal_residual - negative_residual + positive_refine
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
            "positive_residual_logit": proposal_residual + positive_refine,
            "negative_residual_logit": negative_residual,
            "seg_delta": seg_delta,
            "soft_delta": soft_delta,
            "box_delta": box_delta,
            "neg_delta": neg_delta,
            "refine_delta": refine_delta,
            "proposal_logit": proposal_logit,
            "proposal_prob": proposal_prob,
            "proposal_residual_logit": proposal_residual,
            "audited_logit": audited_logit,
            "audited_prob": audited_prob,
            "audit_mask": audit_mask,
            "boundary_mask": boundary_mask,
            "path_scales": path_scales,
        }
        if keep_mask is not None:
            outputs["residual_keep_mask"] = keep_mask
        return outputs


def build_fusion_architecture(arch: str, **kwargs) -> nn.Module:
    if arch == "residual":
        return EdgeBaseNegativeResidualFusion3D(**kwargs)
    if arch == "softmax":
        return SoftmaxEvidenceNegativeFusion3D(**kwargs)
    if arch == "cot":
        return ChainOfThoughtNegativeFusion3D(**kwargs)
    if arch == "cot_v2":
        return AuditedChainOfThoughtFusion3D(**kwargs)
    if arch == "cot_residual":
        return ResidualChainOfThoughtFusion3D(**kwargs)
    raise ValueError(f"unknown fusion architecture: {arch}")
