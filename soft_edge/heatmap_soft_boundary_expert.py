"""
Heatmap / soft-boundary expert for 3D lesion segmentation MoE.

This module is Windows-friendly and only depends on PyTorch, NumPy and SciPy.
It is designed to work with nnU-Net preprocessed arrays after they have been
loaded into memory:

    image patch -> HeatmapSoftBoundaryExpert3D -> heatmap/SDM/boundary logits
    label patch -> make_heatmap_boundary_targets -> supervision targets

The final MoE gate can use the predicted heatmap and soft boundary logits as
additional expert channels.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from scipy import ndimage as ndi
from torch import Tensor, nn
import torch.nn.functional as F


ArrayLike = np.ndarray | Tensor


@dataclass(frozen=True)
class HeatmapTargetConfig:
    """Target generation settings for lesion heatmap and soft boundary maps."""

    gaussian_sigma: float | None = None
    gaussian_sigma_scale: float = 0.25
    max_sdm_distance: float = 20.0
    boundary_width: float = 3.0
    foreground_label: int | None = None


def _to_numpy_3d(mask: ArrayLike) -> np.ndarray:
    if isinstance(mask, Tensor):
        mask_np = mask.detach().cpu().numpy()
    else:
        mask_np = np.asarray(mask)

    if mask_np.ndim == 5:
        if mask_np.shape[0] != 1 or mask_np.shape[1] != 1:
            raise ValueError(f"Expected one mask with shape [1, 1, D, H, W], got {mask_np.shape}")
        mask_np = mask_np[0, 0]
    elif mask_np.ndim == 4:
        if mask_np.shape[0] != 1:
            raise ValueError(f"Expected one mask with shape [1, D, H, W], got {mask_np.shape}")
        mask_np = mask_np[0]
    elif mask_np.ndim != 3:
        raise ValueError(f"Expected 3D mask, got shape {mask_np.shape}")
    return mask_np


def _binary_mask(mask: ArrayLike, foreground_label: int | None = None) -> np.ndarray:
    mask_np = _to_numpy_3d(mask)
    if foreground_label is None:
        return mask_np > 0
    return mask_np == foreground_label


def connected_component_centers(mask: ArrayLike, foreground_label: int | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Return one center and bbox size per connected lesion component.

    Returns:
        List of (center_zyx, size_zyx), both float NumPy arrays.
    """

    fg = _binary_mask(mask, foreground_label)
    labeled, num = ndi.label(fg)
    centers: list[tuple[np.ndarray, np.ndarray]] = []
    for label in range(1, num + 1):
        coords = np.argwhere(labeled == label)
        if coords.size == 0:
            continue
        mins = coords.min(axis=0)
        maxs = coords.max(axis=0) + 1
        center = (mins + maxs - 1) / 2.0
        size = np.maximum(maxs - mins, 1)
        centers.append((center.astype(np.float32), size.astype(np.float32)))
    return centers


def make_gaussian_center_heatmap(mask: ArrayLike, config: HeatmapTargetConfig | None = None) -> Tensor:
    """
    Create a [1, D, H, W] Gaussian center heatmap from a 3D lesion mask.

    Multiple connected components are combined by voxel-wise max.
    """

    cfg = config or HeatmapTargetConfig()
    fg = _binary_mask(mask, cfg.foreground_label)
    shape = fg.shape
    heatmap = np.zeros(shape, dtype=np.float32)
    components = connected_component_centers(fg)
    if not components:
        return torch.from_numpy(heatmap[None])

    zz, yy, xx = np.meshgrid(
        np.arange(shape[0], dtype=np.float32),
        np.arange(shape[1], dtype=np.float32),
        np.arange(shape[2], dtype=np.float32),
        indexing="ij",
    )
    for center, size in components:
        if cfg.gaussian_sigma is None:
            sigma = np.maximum(size * cfg.gaussian_sigma_scale, 1.0)
        else:
            sigma = np.array([cfg.gaussian_sigma] * 3, dtype=np.float32)
        dist = (
            ((zz - center[0]) / sigma[0]) ** 2
            + ((yy - center[1]) / sigma[1]) ** 2
            + ((xx - center[2]) / sigma[2]) ** 2
        )
        heatmap = np.maximum(heatmap, np.exp(-0.5 * dist).astype(np.float32))
    return torch.from_numpy(heatmap[None])


def make_signed_distance_map(mask: ArrayLike, config: HeatmapTargetConfig | None = None) -> Tensor:
    """
    Create a normalized signed distance map [1, D, H, W].

    Convention:
        positive values: inside lesion
        negative values: outside lesion
        zero: boundary area
    """

    cfg = config or HeatmapTargetConfig()
    fg = _binary_mask(mask, cfg.foreground_label)
    if fg.any():
        inside = ndi.distance_transform_edt(fg)
        outside = ndi.distance_transform_edt(~fg)
        sdm = inside - outside
    else:
        sdm = np.full(fg.shape, fill_value=-cfg.max_sdm_distance, dtype=np.float32)
    sdm = np.clip(sdm, -cfg.max_sdm_distance, cfg.max_sdm_distance)
    sdm = (sdm / max(cfg.max_sdm_distance, 1e-6)).astype(np.float32)
    return torch.from_numpy(sdm[None])


def make_soft_boundary_map(mask: ArrayLike, config: HeatmapTargetConfig | None = None) -> Tensor:
    """
    Create a [1, D, H, W] soft boundary target from the absolute SDM.

    Values are high near the boundary and decay away from it.
    """

    cfg = config or HeatmapTargetConfig()
    fg = _binary_mask(mask, cfg.foreground_label)
    if fg.any():
        inside = ndi.distance_transform_edt(fg)
        outside = ndi.distance_transform_edt(~fg)
        abs_distance = np.where(fg, inside, outside)
    else:
        return torch.zeros((1, *fg.shape), dtype=torch.float32)
    boundary = np.exp(-abs_distance / max(cfg.boundary_width, 1e-6)).astype(np.float32)
    return torch.from_numpy(boundary[None])


def make_heatmap_boundary_targets(
    mask: ArrayLike,
    config: HeatmapTargetConfig | None = None,
    device: torch.device | str | None = None,
) -> dict[str, Tensor]:
    """Generate all supervision targets for this expert."""

    targets = {
        "center_heatmap": make_gaussian_center_heatmap(mask, config),
        "signed_distance": make_signed_distance_map(mask, config),
        "soft_boundary": make_soft_boundary_map(mask, config),
    }
    if device is not None:
        targets = {key: value.to(device=device) for key, value in targets.items()}
    return targets


class ConvBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_channels, affine=True),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class ResidualBlock3D(nn.Module):
    def __init__(self, channels: int, dilation: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation, bias=False),
            nn.InstanceNorm3d(channels, affine=True),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Conv3d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation, bias=False),
            nn.InstanceNorm3d(channels, affine=True),
        )
        self.act = nn.LeakyReLU(negative_slope=0.01, inplace=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.act(x + self.block(x))


class MultiTaskResidualRefineHead3D(nn.Module):
    """Image-conditioned residual refinement for the three soft-boundary heads."""

    def __init__(self, in_channels: int, out_channels: int = 3, hidden_channels: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            ConvBlock3D(in_channels, hidden_channels),
            ResidualBlock3D(hidden_channels, dilation=1),
            ResidualBlock3D(hidden_channels, dilation=2),
            nn.Conv3d(hidden_channels, out_channels, kernel_size=1),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class HeatmapSoftBoundaryExpert3D(nn.Module):
    """
    Lightweight 3D U-Net style expert with three heads:
        center_heatmap_logits: BCE/Focal target
        signed_distance: SmoothL1/L1 regression target
        soft_boundary_logits: BCE target
    """

    def __init__(self, in_channels: int = 1, base_channels: int = 16):
        super().__init__()
        self.enc1 = ConvBlock3D(in_channels, base_channels)
        self.enc2 = ConvBlock3D(base_channels, base_channels * 2)
        self.enc3 = ConvBlock3D(base_channels * 2, base_channels * 4)
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
        self.up2 = nn.ConvTranspose3d(base_channels * 4, base_channels * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock3D(base_channels * 4, base_channels * 2)
        self.up1 = nn.ConvTranspose3d(base_channels * 2, base_channels, kernel_size=2, stride=2)
        self.dec1 = ConvBlock3D(base_channels * 2, base_channels)

        self.center_head = nn.Conv3d(base_channels, 1, kernel_size=1)
        self.sdm_head = nn.Conv3d(base_channels, 1, kernel_size=1)
        self.boundary_head = nn.Conv3d(base_channels, 1, kernel_size=1)

    def forward(self, image: Tensor) -> dict[str, Tensor]:
        x1 = self.enc1(image)
        x2 = self.enc2(self.pool(x1))
        x3 = self.enc3(self.pool(x2))

        y2 = self.up2(x3)
        if y2.shape[2:] != x2.shape[2:]:
            y2 = F.interpolate(y2, size=x2.shape[2:], mode="trilinear", align_corners=False)
        y2 = self.dec2(torch.cat([y2, x2], dim=1))

        y1 = self.up1(y2)
        if y1.shape[2:] != x1.shape[2:]:
            y1 = F.interpolate(y1, size=x1.shape[2:], mode="trilinear", align_corners=False)
        y1 = self.dec1(torch.cat([y1, x1], dim=1))

        return {
            "center_heatmap_logits": self.center_head(y1),
            "signed_distance": torch.tanh(self.sdm_head(y1)),
            "soft_boundary_logits": self.boundary_head(y1),
        }


def _import_object(import_path: str):
    module_name, object_name = import_path.rsplit(".", 1)
    return getattr(importlib.import_module(module_name), object_name)


def _resolve_plan_imports(arch_kwargs: dict, import_keys: Sequence[str]) -> dict:
    resolved = dict(arch_kwargs)
    for key in import_keys:
        if key in resolved and isinstance(resolved[key], str):
            resolved[key] = _import_object(resolved[key])
    return resolved


class PlanBasedSoftBoundaryUNet3D(nn.Module):
    """
    Soft-boundary expert built from nnU-Net's actual plan architecture.

    It reads nnUNetPlans.json, constructs the configured PlainConvUNet from
    dynamic_network_architectures, and changes num_classes to 3 so the network
    emits:
        channel 0: center_heatmap_logits
        channel 1: signed_distance raw value, passed through tanh
        channel 2: soft_boundary_logits
    """

    def __init__(
        self,
        plans_json: str | Path,
        configuration: str = "3d_fullres",
        in_channels: int = 1,
        out_channels: int = 3,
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
            self.refine_head = MultiTaskResidualRefineHead3D(
                in_channels=in_channels + out_channels,
                out_channels=out_channels,
                hidden_channels=refine_channels,
            )

    def forward(self, image: Tensor) -> dict[str, Tensor]:
        output = self.network(image)
        if isinstance(output, (list, tuple)):
            output = output[0]
        pre_output = output
        if self.refine:
            output = output + self.refine_head(torch.cat([image, output], dim=1))
        return {
            "center_heatmap_logits": output[:, 0:1],
            "signed_distance": torch.tanh(output[:, 1:2]),
            "soft_boundary_logits": output[:, 2:3],
            "center_heatmap_pre_logits": pre_output[:, 0:1],
            "signed_distance_pre": torch.tanh(pre_output[:, 1:2]),
            "soft_boundary_pre_logits": pre_output[:, 2:3],
        }


class HeatmapSoftBoundaryLoss(nn.Module):
    """
    Distance-field-first supervision for the dense soft expert.

    SDM is the primary objective. The soft boundary target is used twice:
        1. as an auxiliary boundary prediction target;
        2. as a voxel-wise weight for SDM regression near lesion boundaries.
    """

    def __init__(
        self,
        center_weight: float = 0.15,
        sdm_weight: float = 1.0,
        boundary_weight: float = 0.25,
        sdm_boundary_weight: float = 2.0,
    ):
        super().__init__()
        self.center_weight = center_weight
        self.sdm_weight = sdm_weight
        self.boundary_weight = boundary_weight
        self.sdm_boundary_weight = sdm_boundary_weight

    def forward(self, outputs: Mapping[str, Tensor], targets: Mapping[str, Tensor]) -> Tensor:
        center_target = targets["center_heatmap"].to(
            device=outputs["center_heatmap_logits"].device,
            dtype=outputs["center_heatmap_logits"].dtype,
        )
        sdm_target = targets["signed_distance"].to(
            device=outputs["signed_distance"].device,
            dtype=outputs["signed_distance"].dtype,
        )
        boundary_target = targets["soft_boundary"].to(
            device=outputs["soft_boundary_logits"].device,
            dtype=outputs["soft_boundary_logits"].dtype,
        )

        center_loss = F.binary_cross_entropy_with_logits(
            outputs["center_heatmap_logits"],
            center_target,
        )
        sdm_voxel_loss = F.smooth_l1_loss(outputs["signed_distance"], sdm_target, reduction="none")
        sdm_loss_weight = 1.0 + self.sdm_boundary_weight * boundary_target
        sdm_loss = (sdm_voxel_loss * sdm_loss_weight).sum() / sdm_loss_weight.sum().clamp_min(1.0)
        boundary_loss = F.binary_cross_entropy_with_logits(
            outputs["soft_boundary_logits"],
            boundary_target,
        )
        return self.center_weight * center_loss + self.sdm_weight * sdm_loss + self.boundary_weight * boundary_loss


class FourierFeatureEmbedding(nn.Module):
    """
    Fourier coordinate embedding for implicit neural representation.

    Input coordinates are expected in z, y, x order and normalized to [-1, 1].
    """

    def __init__(self, in_dims: int = 3, num_frequencies: int = 6, include_input: bool = True):
        super().__init__()
        self.in_dims = in_dims
        self.num_frequencies = num_frequencies
        self.include_input = include_input
        frequencies = 2.0 ** torch.arange(num_frequencies, dtype=torch.float32)
        self.register_buffer("frequencies", frequencies, persistent=False)
        self.out_channels = (in_dims if include_input else 0) + 2 * in_dims * num_frequencies

    def forward(self, coords: Tensor) -> Tensor:
        pieces = [coords] if self.include_input else []
        scaled = coords.unsqueeze(-1) * self.frequencies
        scaled = torch.pi * scaled
        pieces.append(torch.sin(scaled).flatten(start_dim=-2))
        pieces.append(torch.cos(scaled).flatten(start_dim=-2))
        return torch.cat(pieces, dim=-1)


def make_normalized_coord_grid(
    spatial_shape: Sequence[int],
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """
    Create dense coordinates [D*H*W, 3] in normalized z, y, x order.

    The values are in [-1, 1], matching PyTorch grid_sample's coordinate range
    after reordering to x, y, z.
    """

    if len(spatial_shape) != 3:
        raise ValueError("spatial_shape must be [D, H, W]")
    d, h, w = map(int, spatial_shape)
    zz = torch.linspace(-1.0, 1.0, d, device=device, dtype=dtype)
    yy = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype)
    xx = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype)
    grid = torch.meshgrid(zz, yy, xx, indexing="ij")
    return torch.stack(grid, dim=-1).reshape(-1, 3)


def voxel_indices_to_normalized_coords(indices_zyx: Tensor, spatial_shape: Sequence[int]) -> Tensor:
    """Convert voxel indices [N, 3] in z, y, x order to normalized coordinates [-1, 1]."""

    if len(spatial_shape) != 3:
        raise ValueError("spatial_shape must be [D, H, W]")
    shape = torch.tensor(spatial_shape, dtype=torch.float32, device=indices_zyx.device).clamp_min(2.0)
    return 2.0 * indices_zyx.to(dtype=torch.float32) / (shape - 1.0) - 1.0


def sample_implicit_points(
    mask: ArrayLike,
    num_points: int = 8192,
    boundary_fraction: float = 0.7,
    foreground_fraction: float = 0.15,
    boundary_width: float = 3.0,
    device: torch.device | str | None = None,
) -> Tensor:
    """
    Sample z, y, x normalized coordinates for implicit expert training.

    Sampling is biased toward the lesion boundary because that is where the
    implicit expert should add value over a standard dense segmentation head.
    """

    mask_np = _binary_mask(mask)
    spatial_shape = mask_np.shape
    if num_points <= 0:
        raise ValueError("num_points must be positive")

    if mask_np.any():
        inside = ndi.distance_transform_edt(mask_np)
        outside = ndi.distance_transform_edt(~mask_np)
        abs_distance = np.where(mask_np, inside, outside)
        boundary_pool = np.argwhere(abs_distance <= boundary_width)
        fg_pool = np.argwhere(mask_np)
        bg_pool = np.argwhere(~mask_np)
    else:
        boundary_pool = np.empty((0, 3), dtype=np.int64)
        fg_pool = np.empty((0, 3), dtype=np.int64)
        bg_pool = np.argwhere(~mask_np)

    n_boundary = int(round(num_points * boundary_fraction))
    n_fg = int(round(num_points * foreground_fraction))
    n_bg = num_points - n_boundary - n_fg

    def draw(pool: np.ndarray, count: int) -> np.ndarray:
        if count <= 0:
            return np.empty((0, 3), dtype=np.int64)
        if pool.size == 0:
            pool = np.argwhere(np.ones(spatial_shape, dtype=bool))
        choice = np.random.choice(pool.shape[0], size=count, replace=pool.shape[0] < count)
        return pool[choice]

    samples = np.concatenate(
        [draw(boundary_pool, n_boundary), draw(fg_pool, n_fg), draw(bg_pool, n_bg)],
        axis=0,
    )
    np.random.shuffle(samples)
    indices = torch.from_numpy(samples).to(device=device)
    return voxel_indices_to_normalized_coords(indices, spatial_shape)


def gather_targets_at_coords(targets: Mapping[str, Tensor], coords_zyx: Tensor) -> dict[str, Tensor]:
    """
    Sample dense target maps at normalized z, y, x coordinates.

    Args:
        targets: target maps shaped [1, D, H, W] or [B, 1, D, H, W].
        coords_zyx: [N, 3] or [B, N, 3], normalized to [-1, 1].
    """

    if coords_zyx.ndim == 2:
        coords_batched = coords_zyx.unsqueeze(0)
    elif coords_zyx.ndim == 3:
        coords_batched = coords_zyx
    else:
        raise ValueError("coords_zyx must be [N, 3] or [B, N, 3]")

    grid = coords_batched[..., [2, 1, 0]].view(coords_batched.shape[0], coords_batched.shape[1], 1, 1, 3)
    sampled = {}
    for key, value in targets.items():
        if value.ndim == 4:
            volume = value.unsqueeze(0)
        elif value.ndim == 5:
            volume = value
        else:
            raise ValueError(f"Target {key} must be [1,D,H,W] or [B,1,D,H,W], got {tuple(value.shape)}")
        volume = volume.to(device=coords_batched.device, dtype=torch.float32)
        if volume.shape[0] == 1 and coords_batched.shape[0] > 1:
            volume = volume.expand(coords_batched.shape[0], -1, -1, -1, -1)
        sampled_value = F.grid_sample(volume, grid, mode="bilinear", align_corners=True)
        sampled[key] = sampled_value[:, :, :, 0, 0].transpose(1, 2).contiguous()
    return sampled


class ImplicitSoftBoundaryExpert3D(nn.Module):
    """
    Conditional implicit neural representation for lesion soft boundary.

    The model extracts a feature volume from the CT patch, samples local features
    at arbitrary coordinates, appends Fourier coordinate features, and predicts:
        occupancy_logit: lesion probability at the queried point
        signed_distance: normalized SDF value at the queried point
        soft_boundary_logit: boundary probability at the queried point
    """

    def __init__(
        self,
        in_channels: int = 1,
        feature_channels: int = 32,
        hidden_channels: int = 128,
        num_frequencies: int = 6,
    ):
        super().__init__()
        self.feature_encoder = nn.Sequential(
            ConvBlock3D(in_channels, feature_channels),
            ConvBlock3D(feature_channels, feature_channels),
        )
        self.coord_embedding = FourierFeatureEmbedding(3, num_frequencies=num_frequencies, include_input=True)
        mlp_in = feature_channels + self.coord_embedding.out_channels
        self.mlp = nn.Sequential(
            nn.Linear(mlp_in, hidden_channels),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_channels, 3),
        )

    @staticmethod
    def sample_features(feature_volume: Tensor, coords_zyx: Tensor) -> Tensor:
        if coords_zyx.ndim == 2:
            coords_zyx = coords_zyx.unsqueeze(0).expand(feature_volume.shape[0], -1, -1)
        if coords_zyx.ndim != 3:
            raise ValueError("coords_zyx must be [N, 3] or [B, N, 3]")
        if coords_zyx.shape[0] != feature_volume.shape[0]:
            raise ValueError("coords batch size must match feature_volume batch size")

        grid = coords_zyx[..., [2, 1, 0]].view(coords_zyx.shape[0], coords_zyx.shape[1], 1, 1, 3)
        sampled = F.grid_sample(feature_volume, grid, mode="bilinear", align_corners=True)
        return sampled[:, :, :, 0, 0].transpose(1, 2).contiguous()

    def forward(self, image: Tensor, coords_zyx: Tensor) -> dict[str, Tensor]:
        features = self.feature_encoder(image)
        if coords_zyx.ndim == 2:
            coords_batched = coords_zyx.unsqueeze(0).expand(image.shape[0], -1, -1)
        else:
            coords_batched = coords_zyx
        local_features = self.sample_features(features, coords_batched)
        coord_features = self.coord_embedding(coords_batched.to(dtype=local_features.dtype))
        pred = self.mlp(torch.cat([local_features, coord_features], dim=-1))
        return {
            "occupancy_logits": pred[..., 0:1],
            "signed_distance": torch.tanh(pred[..., 1:2]),
            "soft_boundary_logits": pred[..., 2:3],
        }

    def query_dense(self, image: Tensor, chunk_size: int = 65536) -> dict[str, Tensor]:
        """
        Query the implicit expert on every voxel and return dense maps [B,1,D,H,W].
        """

        spatial_shape = image.shape[2:]
        coords = make_normalized_coord_grid(spatial_shape, device=image.device, dtype=image.dtype)
        outputs: dict[str, list[Tensor]] = {
            "occupancy_logits": [],
            "signed_distance": [],
            "soft_boundary_logits": [],
        }
        for start in range(0, coords.shape[0], chunk_size):
            chunk = coords[start : start + chunk_size]
            chunk_outputs = self.forward(image, chunk)
            for key in outputs:
                outputs[key].append(chunk_outputs[key])

        dense = {}
        for key, values in outputs.items():
            merged = torch.cat(values, dim=1)
            dense[key] = merged.transpose(1, 2).reshape(image.shape[0], 1, *spatial_shape)
        return dense


class MultiScaleImplicitSoftBoundaryExpert3D(nn.Module):
    """
    Deeper conditional INR with local and downsampled context features.

    This is intended as the stronger implicit expert. It keeps the same output
    keys as ImplicitSoftBoundaryExpert3D.
    """

    def __init__(
        self,
        in_channels: int = 1,
        local_channels: int = 24,
        context_channels: int = 32,
        hidden_channels: int = 128,
        num_frequencies: int = 6,
        mlp_layers: int = 3,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.local_encoder = nn.Sequential(
            ConvBlock3D(in_channels, local_channels),
            ResidualBlock3D(local_channels, dilation=1),
            ResidualBlock3D(local_channels, dilation=2),
        )
        self.context_encoder = nn.Sequential(
            nn.AvgPool3d(kernel_size=2, stride=2, ceil_mode=True),
            ConvBlock3D(in_channels, context_channels),
            ResidualBlock3D(context_channels, dilation=1),
            ResidualBlock3D(context_channels, dilation=2),
        )
        self.coord_embedding = FourierFeatureEmbedding(3, num_frequencies=num_frequencies, include_input=True)
        mlp_in = local_channels + context_channels + self.coord_embedding.out_channels
        layers: list[nn.Module] = []
        for idx in range(max(int(mlp_layers), 1)):
            layers.append(nn.Linear(mlp_in if idx == 0 else hidden_channels, hidden_channels))
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0.0:
                layers.append(nn.Dropout(p=float(dropout)))
        layers.append(nn.Linear(hidden_channels, 3))
        self.mlp = nn.Sequential(*layers)

    @staticmethod
    def _sample_features(feature_volume: Tensor, coords_zyx: Tensor) -> Tensor:
        if coords_zyx.ndim == 2:
            coords_zyx = coords_zyx.unsqueeze(0).expand(feature_volume.shape[0], -1, -1)
        grid = coords_zyx[..., [2, 1, 0]].view(coords_zyx.shape[0], coords_zyx.shape[1], 1, 1, 3)
        sampled = F.grid_sample(feature_volume, grid, mode="bilinear", align_corners=True)
        return sampled[:, :, :, 0, 0].transpose(1, 2).contiguous()

    def forward(self, image: Tensor, coords_zyx: Tensor) -> dict[str, Tensor]:
        if coords_zyx.ndim == 2:
            coords_batched = coords_zyx.unsqueeze(0).expand(image.shape[0], -1, -1)
        else:
            coords_batched = coords_zyx
        local_features = self._sample_features(self.local_encoder(image), coords_batched)
        context_features = self._sample_features(self.context_encoder(image), coords_batched)
        coord_features = self.coord_embedding(coords_batched.to(dtype=local_features.dtype))
        pred = self.mlp(torch.cat([local_features, context_features, coord_features], dim=-1))
        return {
            "occupancy_logits": pred[..., 0:1],
            "signed_distance": torch.tanh(pred[..., 1:2]),
            "soft_boundary_logits": pred[..., 2:3],
        }

    def query_dense(self, image: Tensor, chunk_size: int = 65536) -> dict[str, Tensor]:
        spatial_shape = image.shape[2:]
        coords = make_normalized_coord_grid(spatial_shape, device=image.device, dtype=image.dtype)
        outputs: dict[str, list[Tensor]] = {
            "occupancy_logits": [],
            "signed_distance": [],
            "soft_boundary_logits": [],
        }
        for start in range(0, coords.shape[0], chunk_size):
            chunk_outputs = self.forward(image, coords[start : start + chunk_size])
            for key in outputs:
                outputs[key].append(chunk_outputs[key])
        dense = {}
        for key, values in outputs.items():
            merged = torch.cat(values, dim=1)
            dense[key] = merged.transpose(1, 2).reshape(image.shape[0], 1, *spatial_shape)
        return dense


class ImplicitSoftBoundaryLoss(nn.Module):
    """
    Distance-field-first supervision for the implicit neural representation.

    Point sampling is already boundary-biased in the cache. This loss additionally
    upweights SDM errors at points with high soft-boundary target values.
    """

    def __init__(
        self,
        occupancy_weight: float = 0.25,
        sdm_weight: float = 1.0,
        boundary_weight: float = 0.25,
        sdm_boundary_weight: float = 2.0,
    ):
        super().__init__()
        self.occupancy_weight = occupancy_weight
        self.sdm_weight = sdm_weight
        self.boundary_weight = boundary_weight
        self.sdm_boundary_weight = sdm_boundary_weight

    def forward(self, outputs: Mapping[str, Tensor], point_targets: Mapping[str, Tensor]) -> Tensor:
        occupancy_target = point_targets["occupancy"].to(
            device=outputs["occupancy_logits"].device,
            dtype=outputs["occupancy_logits"].dtype,
        )
        sdm_target = point_targets["signed_distance"].to(
            device=outputs["signed_distance"].device,
            dtype=outputs["signed_distance"].dtype,
        )
        boundary_target = point_targets["soft_boundary"].to(
            device=outputs["soft_boundary_logits"].device,
            dtype=outputs["soft_boundary_logits"].dtype,
        )

        occupancy_loss = F.binary_cross_entropy_with_logits(
            outputs["occupancy_logits"],
            occupancy_target,
        )
        sdm_point_loss = F.smooth_l1_loss(outputs["signed_distance"], sdm_target, reduction="none")
        sdm_loss_weight = 1.0 + self.sdm_boundary_weight * boundary_target
        sdm_loss = (sdm_point_loss * sdm_loss_weight).sum() / sdm_loss_weight.sum().clamp_min(1.0)
        boundary_loss = F.binary_cross_entropy_with_logits(
            outputs["soft_boundary_logits"],
            boundary_target,
        )
        return self.occupancy_weight * occupancy_loss + self.sdm_weight * sdm_loss + self.boundary_weight * boundary_loss


def _smoke_test() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mask = torch.zeros((64, 64, 64), dtype=torch.float32)
    mask[20:36, 18:42, 22:48] = 1
    targets = make_heatmap_boundary_targets(mask, device=device)

    model = HeatmapSoftBoundaryExpert3D(in_channels=1, base_channels=8).to(device)
    image = torch.randn((1, 1, 64, 64, 64), device=device)
    outputs = model(image)
    loss = HeatmapSoftBoundaryLoss()(outputs, {k: v.unsqueeze(0) for k, v in targets.items()})

    print("device:", device)
    print("output shapes:", {key: tuple(value.shape) for key, value in outputs.items()})
    print("target shapes:", {key: tuple(value.shape) for key, value in targets.items()})
    print("target max:", {key: float(value.max()) for key, value in targets.items()})
    print("loss:", float(loss.detach().cpu()))

    implicit = ImplicitSoftBoundaryExpert3D(in_channels=1, feature_channels=8, hidden_channels=32).to(device)
    coords = sample_implicit_points(mask, num_points=2048, device=device)
    implicit_outputs = implicit(image, coords)
    point_targets = gather_targets_at_coords(
        {
            "occupancy": mask[None].to(device),
            "signed_distance": targets["signed_distance"],
            "soft_boundary": targets["soft_boundary"],
        },
        coords,
    )
    implicit_loss = ImplicitSoftBoundaryLoss()(implicit_outputs, point_targets)
    dense_outputs = implicit.query_dense(image, chunk_size=32768)
    print("implicit point output shapes:", {key: tuple(value.shape) for key, value in implicit_outputs.items()})
    print("implicit dense output shapes:", {key: tuple(value.shape) for key, value in dense_outputs.items()})
    print("implicit loss:", float(implicit_loss.detach().cpu()))

    default_plans = Path(r"data/nnUNetPlans.json")
    if default_plans.is_file():
        plan_model = PlanBasedSoftBoundaryUNet3D(default_plans, configuration="3d_fullres").to(device).eval()
        plan_image = torch.randn((1, 1, 32, 32, 32), device=device)
        with torch.no_grad():
            plan_outputs = plan_model(plan_image)
        print("plan model patch_size:", plan_model.patch_size)
        print("plan model spacing:", plan_model.spacing)
        print("plan model params:", sum(p.numel() for p in plan_model.parameters()))
        print("plan model output shapes:", {key: tuple(value.shape) for key, value in plan_outputs.items()})


if __name__ == "__main__":
    _smoke_test()

