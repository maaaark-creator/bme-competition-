from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Mapping, Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def _import_object(import_path: str):
    module_name, object_name = import_path.rsplit(".", 1)
    return getattr(importlib.import_module(module_name), object_name)


def _resolve_plan_imports(arch_kwargs: dict, import_keys: Sequence[str]) -> dict:
    resolved = dict(arch_kwargs)
    for key in import_keys:
        if key in resolved and isinstance(resolved[key], str):
            resolved[key] = _import_object(resolved[key])
    return resolved


def resize_target_nearest(target: Tensor, spatial_shape: tuple[int, int, int]) -> Tensor:
    if target.shape[2:] == spatial_shape:
        return target
    return F.interpolate(target.float(), size=spatial_shape, mode="nearest")


def soft_dice_loss_with_logits(logits: Tensor, target: Tensor, eps: float = 1e-6) -> Tensor:
    target = target.to(device=logits.device, dtype=logits.dtype)
    prob = torch.sigmoid(logits)
    reduce_dims = tuple(range(2, logits.ndim))
    intersection = (prob * target).sum(dim=reduce_dims)
    denominator = prob.sum(dim=reduce_dims) + target.sum(dim=reduce_dims)
    dice = (2.0 * intersection + eps) / (denominator + eps)
    return 1.0 - dice.mean()


def weighted_bce_with_logits(logits: Tensor, target: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    target = target.to(device=logits.device, dtype=logits.dtype)
    weight = weight.to(device=logits.device, dtype=logits.dtype)
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (loss * weight).sum() / weight.sum().clamp_min(eps)


def dilate_binary_mask(mask: Tensor, kernel_size: int) -> Tensor:
    kernel_size = int(kernel_size)
    if kernel_size <= 1:
        return mask
    if kernel_size % 2 == 0:
        kernel_size += 1
    padding = kernel_size // 2
    return F.max_pool3d(mask.float(), kernel_size=kernel_size, stride=1, padding=padding)


def estimate_tissue_mask(image: Tensor, blank_epsilon: float = 1e-3, quantile: float = 0.01) -> Tensor:
    """
    Estimate useful non-blank CT content from cached nnU-Net patches.

    The cache may include padded or outside-ROI voxels. Those regions should not
    dominate the suppressor target, so the negative target is restricted to
    voxels that differ from a per-channel low-percentile baseline.
    """

    image_f = image.detach().float()
    flat = image_f.flatten(2)
    baseline = torch.quantile(flat, q=float(quantile), dim=2, keepdim=True)
    baseline = baseline.view(image_f.shape[0], image_f.shape[1], 1, 1, 1)
    content = (image_f - baseline).abs() > float(blank_epsilon)
    return content.any(dim=1, keepdim=True).to(dtype=image.dtype)


def make_negative_context_targets(
    image: Tensor,
    lesion_target: Tensor,
    tissue_epsilon: float = 1e-3,
    dilation_kernel: int = 9,
    near_lesion_weight: float = 4.0,
    empty_patch_weight: float = 2.0,
) -> dict[str, Tensor]:
    lesion = lesion_target.float()
    tissue = estimate_tissue_mask(image, blank_epsilon=tissue_epsilon).to(device=lesion.device, dtype=lesion.dtype)
    background = 1.0 - lesion
    dilated = dilate_binary_mask(lesion, dilation_kernel).clamp(0.0, 1.0)
    near_lesion = (dilated - lesion).clamp(0.0, 1.0)
    has_lesion = (lesion.flatten(1).sum(dim=1) > 0).to(dtype=lesion.dtype).view(-1, 1, 1, 1, 1)
    empty_patch = 1.0 - has_lesion

    suppress_target = background * tissue
    negative_weight = suppress_target * (1.0 + float(near_lesion_weight) * near_lesion + float(empty_patch_weight) * empty_patch)
    valid_context = torch.maximum(tissue, lesion)
    return {
        "suppress_target": suppress_target,
        "tissue": tissue,
        "near_lesion": near_lesion,
        "negative_weight": negative_weight,
        "valid_context": valid_context,
        "presence_target": has_lesion.flatten(1),
    }


def resize_negative_context_targets(targets: Mapping[str, Tensor], spatial_shape: tuple[int, int, int]) -> dict[str, Tensor]:
    resized: dict[str, Tensor] = {}
    for key, value in targets.items():
        if value.ndim == 5 and value.shape[2:] != spatial_shape:
            resized[key] = F.interpolate(value.float(), size=spatial_shape, mode="nearest")
        else:
            resized[key] = value
    return resized


class PlanBasedNegativeContextUNet3D(nn.Module):
    """
    nnU-Net-plan 3D expert for false-positive suppression evidence.

    Outputs:
        lesion_logits: conservative lesion segmentation logits.
        suppress_logits: voxel-level "this looks like informative non-lesion" logits.
        presence_logit: patch-level lesion presence logit.

    In fusion, suppress_logits should be used as negative evidence, not as a
    replacement segmentation mask.
    """

    def __init__(
        self,
        plans_json: str | Path,
        configuration: str = "3d_fullres",
        in_channels: int = 1,
        deep_supervision: bool = True,
        presence_hidden: int = 32,
        presence_dropout: float = 0.10,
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
        self.deep_supervision = deep_supervision
        self.in_channels = int(in_channels)

        stats_channels = 2 * self.in_channels + 4
        self.presence_head = nn.Sequential(
            nn.Linear(stats_channels, presence_hidden),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Dropout(p=float(presence_dropout)),
            nn.Linear(presence_hidden, 1),
        )

    def _presence_from_logits(self, image: Tensor, lesion_logits: Tensor, suppress_logits: Tensor) -> Tensor:
        spatial_dims = tuple(range(2, image.ndim))
        image_f = image.float()
        stats = [
            image_f.mean(dim=spatial_dims),
            image_f.std(dim=spatial_dims, unbiased=False),
            lesion_logits.float().mean(dim=spatial_dims),
            lesion_logits.float().amax(dim=spatial_dims),
            suppress_logits.float().mean(dim=spatial_dims),
            suppress_logits.float().amax(dim=spatial_dims),
        ]
        pooled = torch.cat(stats, dim=1)
        return self.presence_head(pooled)

    def forward(self, image: Tensor) -> dict[str, Tensor | list[Tensor]]:
        raw_output = self.network(image)
        raw_outputs = list(raw_output) if isinstance(raw_output, (list, tuple)) else [raw_output]
        if raw_outputs[0].shape[1] != 2:
            raise RuntimeError(f"Negative context expert expects 2 output channels, got {raw_outputs[0].shape[1]}")

        lesion_deep_logits = [logits[:, 0:1] for logits in raw_outputs]
        suppress_deep_logits = [logits[:, 1:2] for logits in raw_outputs]
        lesion_logits = lesion_deep_logits[0]
        suppress_logits = suppress_deep_logits[0]
        presence_logit = self._presence_from_logits(image, lesion_logits, suppress_logits)

        return {
            "lesion_logits": lesion_logits,
            "lesion_prob": torch.sigmoid(lesion_logits),
            "suppress_logits": suppress_logits,
            "suppress_prob": torch.sigmoid(suppress_logits),
            "fp_suppress_logits": suppress_logits,
            "fp_suppress_prob": torch.sigmoid(suppress_logits),
            "presence_logit": presence_logit,
            "presence_prob": torch.sigmoid(presence_logit),
            "seg_logits": lesion_logits,
            "seg_prob": torch.sigmoid(lesion_logits),
            "lesion_deep_logits": lesion_deep_logits,
            "suppress_deep_logits": suppress_deep_logits,
        }


class NegativeContextLoss(nn.Module):
    def __init__(
        self,
        lesion_dice_weight: float = 1.0,
        lesion_bce_weight: float = 0.6,
        suppress_bce_weight: float = 0.8,
        presence_bce_weight: float = 0.25,
        fp_penalty_weight: float = 0.45,
        exclusion_weight: float = 0.08,
        lesion_pos_weight: float = 2.0,
        lesion_background_weight: float = 1.0,
        suppress_pos_weight: float = 2.0,
        suppress_lesion_neg_weight: float = 4.0,
        tissue_epsilon: float = 1e-3,
        dilation_kernel: int = 9,
        near_lesion_weight: float = 4.0,
        empty_patch_weight: float = 2.0,
        deep_supervision: bool = True,
    ):
        super().__init__()
        self.lesion_dice_weight = float(lesion_dice_weight)
        self.lesion_bce_weight = float(lesion_bce_weight)
        self.suppress_bce_weight = float(suppress_bce_weight)
        self.presence_bce_weight = float(presence_bce_weight)
        self.fp_penalty_weight = float(fp_penalty_weight)
        self.exclusion_weight = float(exclusion_weight)
        self.lesion_pos_weight = float(lesion_pos_weight)
        self.lesion_background_weight = float(lesion_background_weight)
        self.suppress_pos_weight = float(suppress_pos_weight)
        self.suppress_lesion_neg_weight = float(suppress_lesion_neg_weight)
        self.tissue_epsilon = float(tissue_epsilon)
        self.dilation_kernel = int(dilation_kernel)
        self.near_lesion_weight = float(near_lesion_weight)
        self.empty_patch_weight = float(empty_patch_weight)
        self.deep_supervision = bool(deep_supervision)

    def _single_loss(
        self,
        lesion_logits: Tensor,
        suppress_logits: Tensor,
        target: Tensor,
        base_neg_targets: Mapping[str, Tensor],
    ) -> dict[str, Tensor]:
        spatial_shape = tuple(int(v) for v in lesion_logits.shape[2:])
        lesion_target = resize_target_nearest(target.float(), spatial_shape)
        neg_targets = resize_negative_context_targets(base_neg_targets, spatial_shape)
        suppress_target = neg_targets["suppress_target"].to(dtype=suppress_logits.dtype)
        negative_weight = neg_targets["negative_weight"].to(dtype=lesion_logits.dtype)
        valid_context = neg_targets["valid_context"].to(dtype=lesion_logits.dtype)

        lesion_weight = 1.0 + self.lesion_pos_weight * lesion_target + self.lesion_background_weight * negative_weight
        lesion_dice = soft_dice_loss_with_logits(lesion_logits, lesion_target)
        lesion_bce = weighted_bce_with_logits(lesion_logits, lesion_target, lesion_weight)

        suppress_weight = (
            neg_targets["tissue"].to(dtype=suppress_logits.dtype) * (1.0 + self.suppress_pos_weight * suppress_target)
            + self.suppress_lesion_neg_weight * lesion_target.to(dtype=suppress_logits.dtype)
        )
        suppress_bce = weighted_bce_with_logits(suppress_logits, suppress_target, suppress_weight)

        lesion_prob = torch.sigmoid(lesion_logits.float())
        suppress_prob = torch.sigmoid(suppress_logits.float())
        fp_penalty = (lesion_prob.square() * negative_weight.float()).sum() / negative_weight.float().sum().clamp_min(1e-6)
        exclusion = (F.relu(lesion_prob + suppress_prob - 1.0).square() * valid_context.float()).sum()
        exclusion = exclusion / valid_context.float().sum().clamp_min(1e-6)

        loss = (
            self.lesion_dice_weight * lesion_dice
            + self.lesion_bce_weight * lesion_bce
            + self.suppress_bce_weight * suppress_bce
            + self.fp_penalty_weight * fp_penalty
            + self.exclusion_weight * exclusion
        )
        return {
            "loss": loss,
            "lesion_dice_loss": lesion_dice,
            "lesion_bce": lesion_bce,
            "suppress_bce": suppress_bce,
            "fp_penalty": fp_penalty,
            "exclusion": exclusion,
        }

    def forward(
        self,
        outputs: Mapping[str, Tensor | list[Tensor]],
        target: Tensor,
        image: Tensor,
        return_components: bool = False,
    ):
        lesion_logits_list = outputs.get("lesion_deep_logits", [outputs["lesion_logits"]])
        suppress_logits_list = outputs.get("suppress_deep_logits", [outputs["suppress_logits"]])
        if not isinstance(lesion_logits_list, list):
            lesion_logits_list = [lesion_logits_list]
        if not isinstance(suppress_logits_list, list):
            suppress_logits_list = [suppress_logits_list]

        if self.deep_supervision:
            weights = torch.tensor(
                [1.0 / (2**idx) for idx in range(len(lesion_logits_list))],
                dtype=torch.float32,
                device=target.device,
            )
            weights = weights / weights.sum().clamp_min(1e-6)
        else:
            lesion_logits_list = lesion_logits_list[:1]
            suppress_logits_list = suppress_logits_list[:1]
            weights = torch.ones((1,), dtype=torch.float32, device=target.device)

        total = target.new_tensor(0.0, dtype=torch.float32)
        component_totals: dict[str, Tensor] = {}
        base_neg_targets = make_negative_context_targets(
            image.detach().float(),
            target.detach().float(),
            tissue_epsilon=self.tissue_epsilon,
            dilation_kernel=self.dilation_kernel,
            near_lesion_weight=self.near_lesion_weight,
            empty_patch_weight=self.empty_patch_weight,
        )

        for weight, lesion_logits, suppress_logits in zip(weights, lesion_logits_list, suppress_logits_list, strict=True):
            parts = self._single_loss(lesion_logits, suppress_logits, target, base_neg_targets)
            total = total + weight * parts["loss"].float()
            for key, value in parts.items():
                component_totals[key] = component_totals.get(key, target.new_tensor(0.0, dtype=torch.float32)) + weight * value.float()

        presence_target = (target.float().flatten(1).sum(dim=1) > 0).float().view(-1, 1)
        presence_loss = F.binary_cross_entropy_with_logits(outputs["presence_logit"].float(), presence_target)
        total = total + self.presence_bce_weight * presence_loss
        component_totals["presence_bce"] = presence_loss
        component_totals["loss"] = total

        if return_components:
            return total, component_totals
        return total


def _smoke_test() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    plans_json = Path(r"data/nnUNetPlans.json")
    if not plans_json.is_file():
        print("skip smoke test; missing", plans_json)
        return
    model = PlanBasedNegativeContextUNet3D(plans_json).to(device)
    image = torch.randn((1, 1, 32, 32, 32), device=device)
    target = torch.zeros((1, 1, 32, 32, 32), device=device)
    target[:, :, 10:18, 12:22, 13:21] = 1
    outputs = model(image)
    loss = NegativeContextLoss()(outputs, target, image)
    print("patch_size:", model.patch_size)
    print("outputs:", {key: tuple(value.shape) for key, value in outputs.items() if isinstance(value, Tensor)})
    print("loss:", float(loss.detach().cpu()))


if __name__ == "__main__":
    _smoke_test()

