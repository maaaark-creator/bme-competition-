"""
Normal lesion segmentation expert for the gated MoE system.

This expert follows the nnU-Net plan architecture from nnUNetPlans.json and
emits standard lesion segmentation logits. It is intended to be the "regular
segmentation" expert in the four-expert MoE:

    bbox / ROI expert
    soft-edge / implicit-boundary expert
    normal segmentation expert  <- this file
    edge-focused expert
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Sequence

import blosc2
import numpy as np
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


class ConvNormAct3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class ResidualRefineHead3D(nn.Module):
    """Small image-conditioned residual head for checkpoint-friendly finetuning."""

    def __init__(self, in_channels: int, out_channels: int = 1, hidden_channels: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            ConvNormAct3D(in_channels, hidden_channels),
            ConvNormAct3D(hidden_channels, hidden_channels),
            nn.Conv3d(hidden_channels, out_channels, kernel_size=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class PlanBasedNormalSegUNet(nn.Module):
    """
    Standard lesion segmentation expert built from nnU-Net's plan architecture.

    The underlying network uses the exact architecture config from nnUNetPlans.json.
    For binary lesion segmentation, it emits one foreground logit channel by default.
    """

    def __init__(
        self,
        plans_json: str | Path,
        configuration: str = "3d_fullres",
        in_channels: int = 1,
        out_channels: int = 1,
        deep_supervision: bool = False,
        refine: bool = False,
        refine_channels: int = 32,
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
        arch_kwargs["num_classes"] = out_channels
        arch_kwargs["deep_supervision"] = deep_supervision
        self.network = network_cls(**arch_kwargs)
        self.plans_path = plans_path
        self.configuration = configuration
        self.patch_size = tuple(config["patch_size"])
        self.spacing = tuple(config["spacing"])
        self.arch_kwargs = arch_kwargs
        self.refine = refine
        if refine:
            self.refine_head = ResidualRefineHead3D(
                in_channels=in_channels + out_channels,
                out_channels=out_channels,
                hidden_channels=refine_channels,
            )

    def forward(self, image: Tensor) -> dict[str, Tensor]:
        seg_logits = self.network(image)
        if isinstance(seg_logits, (list, tuple)):
            seg_logits = seg_logits[0]
        output = {
            "seg_pre_logits": seg_logits,
            "seg_pre_prob": torch.sigmoid(seg_logits),
        }
        if self.refine:
            seg_logits = seg_logits + self.refine_head(torch.cat([image, seg_logits], dim=1))
        output.update(
            {
                "seg_logits": seg_logits,
                "seg_prob": torch.sigmoid(seg_logits),
            }
        )
        return output


def soft_dice_loss_with_logits(logits: Tensor, target: Tensor, eps: float = 1e-6) -> Tensor:
    """Binary soft Dice loss for [B,1,D,H,W] logits and target."""

    target = target.to(device=logits.device, dtype=logits.dtype)
    prob = torch.sigmoid(logits)
    reduce_dims = tuple(range(2, logits.ndim))
    intersection = (prob * target).sum(dim=reduce_dims)
    denominator = prob.sum(dim=reduce_dims) + target.sum(dim=reduce_dims)
    dice = (2.0 * intersection + eps) / (denominator + eps)
    return 1.0 - dice.mean()


class DiceBCELoss(nn.Module):
    """Binary Dice + BCE loss for normal lesion segmentation."""

    def __init__(self, dice_weight: float = 1.0, bce_weight: float = 1.0):
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight

    def forward(self, outputs: dict[str, Tensor], target: Tensor) -> Tensor:
        logits = outputs["seg_logits"]
        target = target.to(device=logits.device, dtype=logits.dtype)
        return self.dice_weight * soft_dice_loss_with_logits(logits, target) + self.bce_weight * F.binary_cross_entropy_with_logits(
            logits, target
        )


def load_nnunet_b2nd_case(preprocessed_folder: str | Path, case_id: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Load a preprocessed nnU-Net v2 case from .b2nd arrays.

    Returns:
        data: np.ndarray, usually [C, D, H, W] for 3D or [C, H, W] for 2D plans.
        seg: np.ndarray, usually [1, D, H, W] or [1, H, W].
    """

    folder = Path(preprocessed_folder)
    data = blosc2.open(urlpath=str(folder / f"{case_id}.b2nd"), mode="r")[:]
    seg = blosc2.open(urlpath=str(folder / f"{case_id}_seg.b2nd"), mode="r")[:]
    return np.asarray(data), np.asarray(seg)


def load_first_b2nd_case(preprocessed_folder: str | Path) -> tuple[str, np.ndarray, np.ndarray]:
    folder = Path(preprocessed_folder)
    case_files = sorted(p for p in folder.glob("*.b2nd") if not p.name.endswith("_seg.b2nd"))
    if not case_files:
        raise FileNotFoundError(f"No .b2nd case files found in {folder}")
    case_id = case_files[0].stem
    data, seg = load_nnunet_b2nd_case(folder, case_id)
    return case_id, data, seg


def _smoke_test() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    plans_json = Path(r"data/nnUNetPlans.json")
    model = PlanBasedNormalSegUNet(plans_json, configuration="3d_fullres").to(device).eval()

    image = torch.randn((1, 1, 32, 32, 32), device=device)
    target = torch.zeros((1, 1, 32, 32, 32), device=device)
    target[:, :, 8:20, 10:24, 12:26] = 1

    with torch.no_grad():
        outputs = model(image)
    loss = DiceBCELoss()(outputs, target)

    print("device:", device)
    print("patch_size:", model.patch_size)
    print("spacing:", model.spacing)
    print("params:", sum(p.numel() for p in model.parameters()))
    print("output shapes:", {key: tuple(value.shape) for key, value in outputs.items()})
    print("loss:", float(loss.detach().cpu()))


if __name__ == "__main__":
    _smoke_test()

