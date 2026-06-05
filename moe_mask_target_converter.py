"""
Mask-to-target conversion utilities for the lesion MoE experts.

Your nnU-Net labels are binary 0/1 masks. That is enough. This file is the
adapter layer that derives the task-specific supervision each expert needs:

    normal_seg  -> binary segmentation target
    edge_focus  -> binary segmentation + hard edge band + edge weight map
    soft_edge   -> center heatmap + signed distance map + soft boundary map
    implicit    -> sampled coordinates + point targets from the soft-edge maps
    box         -> connected-component boxes + optional ROI prior

The expensive dense maps should usually be generated on cropped training
patches, not precomputed for every full-resolution case.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import zlib
from datetime import datetime
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from MoE.box.monai_bbox_expert import boxes_to_roi_prior, mask_to_component_boxes_3d_np
from MoE.edge_focus.edge_focus_expert import make_edge_focus_targets
from MoE.soft_edge.heatmap_soft_boundary_expert import (
    HeatmapTargetConfig,
    gather_targets_at_coords,
    make_heatmap_boundary_targets,
    sample_implicit_points,
)


ALL_TARGET_GROUPS = ("normal", "edge", "soft", "box", "implicit")


@dataclass(frozen=True)
class MoETargetConfig:
    """Settings for deriving expert-specific targets from one binary mask."""

    foreground_label: int | None = 1
    edge_width: float = 2.0
    edge_weight: float = 4.0
    heatmap_gaussian_sigma: float | None = None
    heatmap_gaussian_sigma_scale: float = 0.25
    max_sdm_distance: float = 20.0
    soft_boundary_width: float = 3.0
    bbox_min_voxels: int = 1
    bbox_margin: int = 0
    bbox_connectivity: int = 26
    roi_prior_mode: str = "gaussian"
    roi_sigma_scale: float = 0.25
    implicit_num_points: int = 8192
    implicit_boundary_fraction: float = 0.7
    implicit_foreground_fraction: float = 0.15
    implicit_boundary_width: float = 3.0
    make_implicit_targets: bool = True


@dataclass(frozen=True)
class PatchSamplingConfig:
    """Patch sampling in nnU-Net preprocessed voxel space [D, H, W]."""

    patch_size: tuple[int, int, int] | None = None
    foreground_prob: float = 0.33


@dataclass(frozen=True)
class CacheBuildConfig:
    """Offline patch cache settings."""

    output_folder: Path
    patches_per_case: int = 1
    include_image: bool = False
    dense_dtype: str = "float16"
    compress: bool = False
    overwrite: bool = False
    seed: int = 0
    split_name: str = "train"
    drop_empty_patches: bool = False
    max_empty_fraction: float | None = None
    max_sampling_attempts: int = 20
    min_empty_tissue_fraction: float = 0.005
    blank_epsilon: float = 1e-3


SplitName = Literal["train", "val", "test"]


def list_b2nd_case_ids(preprocessed_folder: str | Path) -> list[str]:
    folder = Path(preprocessed_folder)
    case_ids = sorted(p.stem for p in folder.glob("*.b2nd") if not p.name.endswith("_seg.b2nd"))
    if not case_ids:
        raise FileNotFoundError(f"No image .b2nd files found in {folder}")
    return case_ids


def make_case_splits(
    case_ids: Sequence[str],
    train_fraction: float = 0.8,
    val_fraction: float = 0.1,
    test_fraction: float = 0.1,
    seed: int = 0,
) -> dict[str, list[str]]:
    """Create reproducible case-level train/val/test splits."""

    total_fraction = train_fraction + val_fraction + test_fraction
    if not np.isclose(total_fraction, 1.0):
        raise ValueError(f"split fractions must sum to 1, got {total_fraction}")
    shuffled = list(case_ids)
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    n_train = int(round(n * train_fraction))
    n_val = int(round(n * val_fraction))
    n_train = min(max(n_train, 0), n)
    n_val = min(max(n_val, 0), n - n_train)
    return {
        "train": sorted(shuffled[:n_train]),
        "val": sorted(shuffled[n_train : n_train + n_val]),
        "test": sorted(shuffled[n_train + n_val :]),
    }


def load_or_create_case_splits(
    preprocessed_folder: str | Path,
    splits_path: str | Path,
    train_fraction: float = 0.8,
    val_fraction: float = 0.1,
    test_fraction: float = 0.1,
    seed: int = 0,
    overwrite: bool = False,
) -> dict[str, list[str]]:
    """Load split JSON or create one from available b2nd case ids."""

    path = Path(splits_path)
    if path.is_file() and not overwrite:
        splits = json.loads(path.read_text(encoding="utf-8"))
        return {key: list(value) for key, value in splits.items() if key in {"train", "val", "test"}}

    case_ids = list_b2nd_case_ids(preprocessed_folder)
    splits = make_case_splits(
        case_ids,
        train_fraction=train_fraction,
        val_fraction=val_fraction,
        test_fraction=test_fraction,
        seed=seed,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(splits, indent=2), encoding="utf-8")
    return splits


def load_b2nd_array(path: str | Path) -> np.ndarray:
    try:
        import blosc2
    except ImportError as exc:
        raise ImportError(
            "Reading .b2nd files requires blosc2. Use the nnUNet environment "
            r"(for example D:\anaconda\envs\nnunet\python.exe) or install blosc2."
        ) from exc

    arr = blosc2.open(urlpath=str(path), mode="r")
    return np.asarray(arr[:])


def load_pickle(path: str | Path) -> Any:
    import pickle

    with open(path, "rb") as f:
        return pickle.load(f)


def load_nnunet_b2nd_case(preprocessed_folder: str | Path, case_id: str) -> dict[str, Any]:
    """Load image, segmentation and optional properties for one preprocessed case."""

    folder = Path(preprocessed_folder)
    image_path = folder / f"{case_id}.b2nd"
    seg_path = folder / f"{case_id}_seg.b2nd"
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    if not seg_path.is_file():
        raise FileNotFoundError(seg_path)

    props_path = folder / f"{case_id}.pkl"
    return {
        "case_id": case_id,
        "image": normalize_image_array(load_b2nd_array(image_path)),
        "mask": normalize_mask_array(load_b2nd_array(seg_path)),
        "properties": load_pickle(props_path) if props_path.is_file() else {},
    }


def load_nnunet_b2nd_image(preprocessed_folder: str | Path, case_id: str) -> np.ndarray:
    """Load only the image array for a preprocessed nnU-Net case."""

    folder = Path(preprocessed_folder)
    image_path = folder / f"{case_id}.b2nd"
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    return normalize_image_array(load_b2nd_array(image_path))


def normalize_image_array(image: np.ndarray) -> np.ndarray:
    """Return image as float32 [C, D, H, W]."""

    image = np.asarray(image)
    if image.ndim == 3:
        image = image[None]
    if image.ndim != 4:
        raise ValueError(f"Expected image [C,D,H,W] or [D,H,W], got {image.shape}")
    return np.ascontiguousarray(image.astype(np.float32, copy=False))


def normalize_mask_array(mask: np.ndarray, foreground_label: int | None = 1) -> np.ndarray:
    """Return binary mask as uint8 [D, H, W]."""

    mask = np.asarray(mask)
    if mask.ndim == 4:
        if mask.shape[0] != 1:
            raise ValueError(f"Expected one mask channel [1,D,H,W], got {mask.shape}")
        mask = mask[0]
    if mask.ndim != 3:
        raise ValueError(f"Expected mask [D,H,W], got {mask.shape}")
    binary = mask > 0 if foreground_label is None else mask == foreground_label
    return np.ascontiguousarray(binary.astype(np.uint8))


def crop_image_mask(
    image: np.ndarray,
    mask: np.ndarray,
    start_zyx: Sequence[int],
    patch_size: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Crop image [C,D,H,W] and mask [D,H,W] using z/y/x patch coordinates."""

    z, y, x = (int(v) for v in start_zyx)
    dz, dy, dx = (int(v) for v in patch_size)
    return image[:, z : z + dz, y : y + dy, x : x + dx], mask[z : z + dz, y : y + dy, x : x + dx]


def crop_and_pad_image_mask(
    image: np.ndarray,
    mask: np.ndarray,
    start_zyx: Sequence[int],
    patch_size: Sequence[int],
    image_pad_value: float = 0.0,
    mask_pad_value: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Crop image/mask and pad to exactly patch_size.

    nnU-Net uses crop-and-pad for patches. We use 0 for mask padding because
    these targets are binary foreground/background supervision, not nnU-Net's
    ignore label.
    """

    image_crop, mask_crop = crop_image_mask(image, mask, start_zyx, patch_size)
    target = tuple(int(v) for v in patch_size)
    if mask_crop.shape == target:
        return image_crop, mask_crop

    pad_width_mask = []
    for current, desired in zip(mask_crop.shape, target):
        pad_width_mask.append((0, max(desired - int(current), 0)))
    pad_width_image = [(0, 0), *pad_width_mask]
    image_padded = np.pad(image_crop, pad_width_image, mode="constant", constant_values=image_pad_value)
    mask_padded = np.pad(mask_crop, pad_width_mask, mode="constant", constant_values=mask_pad_value)
    return (
        np.ascontiguousarray(image_padded[:, : target[0], : target[1], : target[2]]),
        np.ascontiguousarray(mask_padded[: target[0], : target[1], : target[2]]),
    )


def crop_image(image: np.ndarray, start_zyx: Sequence[int], patch_size: Sequence[int]) -> np.ndarray:
    """Crop image [C,D,H,W] using z/y/x patch coordinates."""

    z, y, x = (int(v) for v in start_zyx)
    dz, dy, dx = (int(v) for v in patch_size)
    return image[:, z : z + dz, y : y + dy, x : x + dx]


def crop_and_pad_image(
    image: np.ndarray,
    start_zyx: Sequence[int],
    patch_size: Sequence[int],
    image_pad_value: float = 0.0,
) -> np.ndarray:
    """Crop image [C,D,H,W] and pad to exactly patch_size."""

    crop = crop_image(image, start_zyx, patch_size)
    target = tuple(int(v) for v in patch_size)
    if crop.shape[1:] == target:
        return crop
    pad_width = [(0, 0)]
    for current, desired in zip(crop.shape[1:], target):
        pad_width.append((0, max(desired - int(current), 0)))
    padded = np.pad(crop, pad_width, mode="constant", constant_values=image_pad_value)
    return np.ascontiguousarray(padded[:, : target[0], : target[1], : target[2]])


def choose_patch_start_zyx(
    mask: np.ndarray,
    patch_size: Sequence[int],
    foreground_prob: float = 0.33,
    rng: random.Random | None = None,
) -> tuple[int, int, int]:
    """
    Choose a patch start. With foreground_prob, center the patch near a lesion voxel.

    If the case has no foreground, this falls back to uniform random sampling.
    """

    rng = rng or random
    shape = np.asarray(mask.shape, dtype=np.int64)
    patch = np.minimum(np.asarray(patch_size, dtype=np.int64), shape)
    max_start = np.maximum(shape - patch, 0)

    foreground = np.argwhere(mask > 0)
    if foreground.size > 0 and rng.random() < foreground_prob:
        center = foreground[rng.randrange(foreground.shape[0])]
        start = center - patch // 2
        start = np.minimum(np.maximum(start, 0), max_start)
    else:
        start = np.asarray([rng.randint(0, int(v)) if v > 0 else 0 for v in max_start], dtype=np.int64)
    return tuple(int(v) for v in start)


def image_patch_tissue_fraction(image_patch: np.ndarray, blank_epsilon: float = 1e-3) -> float:
    """
    Estimate how much non-blank image content exists in a patch.

    Dataset603 has ROI-masked CT where outside-ROI areas are close to a constant
    background after nnU-Net preprocessing. This function treats voxels that
    differ from the patch/channel low percentile by more than blank_epsilon as
    tissue/content. It is only used to decide whether an empty-mask background
    patch is useful as a negative sample.
    """

    image = normalize_image_array(image_patch)
    content_masks = []
    for channel in image:
        baseline = np.percentile(channel, 1)
        content_masks.append(np.abs(channel - baseline) > blank_epsilon)
    content = np.logical_or.reduce(content_masks)
    return float(content.mean())


def make_normal_seg_target(mask: np.ndarray, device: torch.device | str | None = None) -> Tensor:
    target = torch.from_numpy((mask > 0).astype(np.float32, copy=False))[None]
    return target.to(device=device) if device is not None else target


def make_box_targets(
    mask: np.ndarray,
    config: MoETargetConfig,
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Build connected-component box targets and an ROI prior for a mask patch."""

    boxes_meta = mask_to_component_boxes_3d_np(
        mask,
        foreground_label=1,
        min_voxels=config.bbox_min_voxels,
        margin=config.bbox_margin,
        connectivity=config.bbox_connectivity,
    )
    boxes = torch.tensor([b["box_zyxzyx"] for b in boxes_meta], dtype=torch.float32)
    labels = torch.ones((len(boxes_meta),), dtype=torch.int64)
    if device is not None:
        boxes = boxes.to(device)
        labels = labels.to(device)
    roi_prior = boxes_to_roi_prior(
        boxes,
        spatial_shape=mask.shape,
        mode=config.roi_prior_mode,
        sigma_scale=config.roi_sigma_scale,
        device=device,
    )
    return {
        "boxes": boxes,
        "labels": labels,
        "roi_prior": roi_prior,
        "meta": boxes_meta,
    }


def make_implicit_targets_from_dense(
    mask: np.ndarray,
    normal_seg: Tensor,
    soft_edge: Mapping[str, Tensor],
    config: MoETargetConfig,
    device: torch.device | str | None = None,
) -> dict[str, Tensor]:
    coords = sample_implicit_points(
        mask,
        num_points=config.implicit_num_points,
        boundary_fraction=config.implicit_boundary_fraction,
        foreground_fraction=config.implicit_foreground_fraction,
        boundary_width=config.implicit_boundary_width,
        device=device,
    )
    point_targets = gather_targets_at_coords(
        {
            "occupancy": normal_seg.to(device=device) if device is not None else normal_seg,
            "signed_distance": soft_edge["signed_distance"],
            "soft_boundary": soft_edge["soft_boundary"],
        },
        coords,
    )
    return {
        "coords_zyx": coords,
        "occupancy": point_targets["occupancy"].squeeze(0),
        "signed_distance": point_targets["signed_distance"].squeeze(0),
        "soft_boundary": point_targets["soft_boundary"].squeeze(0),
    }


def make_moe_expert_targets(
    mask: np.ndarray | Tensor,
    config: MoETargetConfig | None = None,
    device: torch.device | str | None = None,
    target_groups: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Derive all expert targets from one binary mask [D,H,W] or [1,D,H,W]."""

    cfg = config or MoETargetConfig()
    groups = set(ALL_TARGET_GROUPS if target_groups is None else target_groups)
    mask_np = normalize_mask_array(np.asarray(mask), foreground_label=cfg.foreground_label)
    targets: dict[str, Any] = {}

    normal_seg = None
    if "normal" in groups:
        normal_seg = make_normal_seg_target(mask_np, device=device)
        targets["normal_seg"] = {"seg": normal_seg}
    if "edge" in groups:
        targets["edge_focus"] = make_edge_focus_targets(
            mask_np,
            edge_width=cfg.edge_width,
            edge_weight=cfg.edge_weight,
            device=device,
        )
    if "soft" in groups:
        heatmap_cfg = HeatmapTargetConfig(
            gaussian_sigma=cfg.heatmap_gaussian_sigma,
            gaussian_sigma_scale=cfg.heatmap_gaussian_sigma_scale,
            max_sdm_distance=cfg.max_sdm_distance,
            boundary_width=cfg.soft_boundary_width,
            foreground_label=1,
        )
        targets["soft_edge"] = make_heatmap_boundary_targets(mask_np, heatmap_cfg, device=device)
    if "box" in groups:
        targets["box"] = make_box_targets(mask_np, cfg, device=device)
    if cfg.make_implicit_targets and "implicit" in groups:
        if normal_seg is None:
            normal_seg = targets["normal_seg"]["seg"]
        soft_edge = targets["soft_edge"]
        targets["implicit_soft_edge"] = make_implicit_targets_from_dense(mask_np, normal_seg, soft_edge, cfg, device)
    return targets


def _tensor_to_numpy(value: Tensor, dtype: np.dtype | str | None = None) -> np.ndarray:
    arr = value.detach().cpu().numpy()
    if dtype is not None:
        arr = arr.astype(dtype, copy=False)
    return np.ascontiguousarray(arr)


def _dense_np_dtype(dtype_name: str) -> np.dtype:
    if dtype_name not in {"float16", "float32"}:
        raise ValueError("dense_dtype must be 'float16' or 'float32'")
    return np.dtype(dtype_name)


def pack_targets_for_npz(
    targets: Mapping[str, Any],
    dense_dtype: str = "float16",
    include_implicit: bool = True,
) -> dict[str, np.ndarray]:
    """Flatten MoE target dictionaries into arrays suitable for np.savez_compressed."""

    dense_np_dtype = _dense_np_dtype(dense_dtype)
    packed: dict[str, np.ndarray] = {}
    if "normal_seg" in targets:
        packed["normal_seg"] = _tensor_to_numpy(targets["normal_seg"]["seg"], np.uint8)
    if "edge_focus" in targets:
        packed.update(
            {
                "edge_seg": _tensor_to_numpy(targets["edge_focus"]["seg"], np.uint8),
                "edge": _tensor_to_numpy(targets["edge_focus"]["edge"], np.uint8),
                "edge_weight": _tensor_to_numpy(targets["edge_focus"]["edge_weight"], dense_np_dtype),
            }
        )
    if "soft_edge" in targets:
        packed.update(
            {
                "center_heatmap": _tensor_to_numpy(targets["soft_edge"]["center_heatmap"], dense_np_dtype),
                "signed_distance": _tensor_to_numpy(targets["soft_edge"]["signed_distance"], dense_np_dtype),
                "soft_boundary": _tensor_to_numpy(targets["soft_edge"]["soft_boundary"], dense_np_dtype),
            }
        )
    if "box" in targets:
        box_meta = targets["box"]["meta"]
        packed.update(
            {
                "box_boxes": _tensor_to_numpy(targets["box"]["boxes"], np.float32),
                "box_labels": _tensor_to_numpy(targets["box"]["labels"], np.int64),
                "box_roi_prior": _tensor_to_numpy(targets["box"]["roi_prior"], dense_np_dtype),
                "box_meta_json": np.asarray(json.dumps(box_meta, ensure_ascii=True)),
            }
        )
    if include_implicit and "implicit_soft_edge" in targets:
        implicit = targets["implicit_soft_edge"]
        packed.update(
            {
                "implicit_coords_zyx": _tensor_to_numpy(implicit["coords_zyx"], np.float32),
                "implicit_occupancy": _tensor_to_numpy(implicit["occupancy"], dense_np_dtype),
                "implicit_signed_distance": _tensor_to_numpy(implicit["signed_distance"], dense_np_dtype),
                "implicit_soft_boundary": _tensor_to_numpy(implicit["soft_boundary"], dense_np_dtype),
            }
        )
    return packed


def unpack_targets_from_npz(
    npz: Mapping[str, np.ndarray],
    target_groups: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Reconstruct the runtime target dictionary from one cached npz sample."""

    groups = set(ALL_TARGET_GROUPS if target_groups is None else target_groups)
    targets: dict[str, Any] = {}
    if "normal" in groups and "normal_seg" in npz:
        targets["normal_seg"] = {"seg": torch.from_numpy(np.asarray(npz["normal_seg"], dtype=np.float32))}
    if "edge" in groups and "edge_seg" in npz:
        targets["edge_focus"] = {
            "seg": torch.from_numpy(np.asarray(npz["edge_seg"], dtype=np.float32)),
            "edge": torch.from_numpy(np.asarray(npz["edge"], dtype=np.float32)),
            "edge_weight": torch.from_numpy(np.asarray(npz["edge_weight"], dtype=np.float32)),
        }
    if "soft" in groups and "center_heatmap" in npz:
        targets["soft_edge"] = {
            "center_heatmap": torch.from_numpy(np.asarray(npz["center_heatmap"], dtype=np.float32)),
            "signed_distance": torch.from_numpy(np.asarray(npz["signed_distance"], dtype=np.float32)),
            "soft_boundary": torch.from_numpy(np.asarray(npz["soft_boundary"], dtype=np.float32)),
        }
    if "box" in groups and "box_boxes" in npz:
        targets["box"] = {
            "boxes": torch.from_numpy(np.asarray(npz["box_boxes"], dtype=np.float32)),
            "labels": torch.from_numpy(np.asarray(npz["box_labels"], dtype=np.int64)),
            "roi_prior": torch.from_numpy(np.asarray(npz["box_roi_prior"], dtype=np.float32)),
            "meta": json.loads(str(np.asarray(npz["box_meta_json"]).item())),
        }
    if "implicit" in groups and "implicit_coords_zyx" in npz:
        targets["implicit_soft_edge"] = {
            "coords_zyx": torch.from_numpy(np.asarray(npz["implicit_coords_zyx"], dtype=np.float32)),
            "occupancy": torch.from_numpy(np.asarray(npz["implicit_occupancy"], dtype=np.float32)),
            "signed_distance": torch.from_numpy(np.asarray(npz["implicit_signed_distance"], dtype=np.float32)),
            "soft_boundary": torch.from_numpy(np.asarray(npz["implicit_soft_boundary"], dtype=np.float32)),
        }
    return targets


def write_jsonl(records: Iterable[Mapping[str, Any]], output_path: str | Path) -> None:
    with Path(output_path).open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=True) + "\n")


def read_jsonl(input_path: str | Path) -> list[dict[str, Any]]:
    with Path(input_path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_moe_target_cache(
    preprocessed_folder: str | Path,
    cache_config: CacheBuildConfig,
    patch_sampling: PatchSamplingConfig,
    target_config: MoETargetConfig,
    case_ids: Iterable[str] | None = None,
    target_groups: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Precompute MoE patch targets from nnU-Net binary masks.

    This writes:
        config.json
        samples.jsonl
        patches/<case_id>__pXXXX.npz or full_cases/<case_id>.npz
    """

    try:
        from tqdm import tqdm
    except ImportError:  # pragma: no cover
        tqdm = lambda x, **_: x

    preprocessed = Path(preprocessed_folder)
    output = Path(cache_config.output_folder)
    sample_dir = output / ("full_cases" if patch_sampling.patch_size is None else "patches")
    output.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)

    resolved_case_ids = list(case_ids) if case_ids is not None else list_b2nd_case_ids(preprocessed)
    groups = tuple(target_groups or ALL_TARGET_GROUPS)
    rng = random.Random(cache_config.seed)
    records: list[dict[str, Any]] = []
    dense_dtype = _dense_np_dtype(cache_config.dense_dtype)
    kept_empty_patches = 0
    kept_foreground_patches = 0
    skipped_empty_patches = 0
    skipped_blank_empty_patches = 0

    if cache_config.max_empty_fraction is not None and not (0.0 <= cache_config.max_empty_fraction <= 1.0):
        raise ValueError("max_empty_fraction must be in [0, 1]")
    if cache_config.max_sampling_attempts < 1:
        raise ValueError("max_sampling_attempts must be >= 1")
    if not (0.0 <= cache_config.min_empty_tissue_fraction <= 1.0):
        raise ValueError("min_empty_tissue_fraction must be in [0, 1]")

    config_record = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "preprocessed_folder": str(preprocessed),
        "cache_kind": "full_case" if patch_sampling.patch_size is None else "patch",
        "patch_sampling": {
            "patch_size": None if patch_sampling.patch_size is None else list(patch_sampling.patch_size),
            "foreground_prob": patch_sampling.foreground_prob,
        },
        "target_config": {
            key: str(value) if isinstance(value, Path) else value for key, value in target_config.__dict__.items()
        },
        "target_groups": list(groups),
        "cache_config": {
            "split_name": cache_config.split_name,
            "patches_per_case": cache_config.patches_per_case,
            "include_image": cache_config.include_image,
            "dense_dtype": cache_config.dense_dtype,
            "compress": cache_config.compress,
            "seed": cache_config.seed,
            "drop_empty_patches": cache_config.drop_empty_patches,
            "max_empty_fraction": cache_config.max_empty_fraction,
            "max_sampling_attempts": cache_config.max_sampling_attempts,
            "min_empty_tissue_fraction": cache_config.min_empty_tissue_fraction,
            "blank_epsilon": cache_config.blank_epsilon,
        },
        "case_count": len(resolved_case_ids),
    }
    (output / "config.json").write_text(json.dumps(config_record, indent=2), encoding="utf-8")

    samples_per_case = 1 if patch_sampling.patch_size is None else cache_config.patches_per_case
    total = len(resolved_case_ids) * samples_per_case
    use_tqdm = bool(getattr(sys.stdout, "isatty", lambda: False)())
    progress = (
        tqdm(
            total=total,
            desc="building MoE target cache",
            unit="case" if patch_sampling.patch_size is None else "patch",
            file=sys.stdout,
            dynamic_ncols=True,
            mininterval=5.0,
        )
        if use_tqdm
        else None
    )
    completed = 0

    def update_progress(case_id: str | None = None) -> None:
        nonlocal completed
        completed += 1
        if progress is not None:
            if case_id is not None:
                progress.set_postfix_str(case_id)
            progress.update(1)
            return
        if completed == 1 or completed == total or completed % 50 == 0:
            suffix = f" case={case_id}" if case_id else ""
            print(f"progress {completed}/{total} split={cache_config.split_name}{suffix}", flush=True)

    try:
        for case_id in resolved_case_ids:
            if progress is not None:
                progress.set_postfix_str(case_id)
            case = load_nnunet_b2nd_case(preprocessed, case_id)
            image = case["image"]
            mask = normalize_mask_array(case["mask"], foreground_label=target_config.foreground_label)
            for patch_idx in range(samples_per_case):
                if patch_sampling.patch_size is None:
                    start = (0, 0, 0)
                    image_patch, mask_patch = image, mask
                    sample_id = case_id
                    npz_path = sample_dir / f"{sample_id}.npz"
                else:
                    start = (0, 0, 0)
                    image_patch = image
                    mask_patch = mask
                    should_retry_empty = cache_config.drop_empty_patches or cache_config.max_empty_fraction is not None
                    tissue_fraction = 1.0
                    for attempt in range(cache_config.max_sampling_attempts):
                        start = choose_patch_start_zyx(
                            mask,
                            patch_sampling.patch_size,
                            foreground_prob=patch_sampling.foreground_prob,
                            rng=rng,
                        )
                        image_patch, mask_patch = crop_and_pad_image_mask(image, mask, start, patch_sampling.patch_size)
                        if int(mask_patch.sum()) > 0:
                            tissue_fraction = 1.0
                            break
                        tissue_fraction = image_patch_tissue_fraction(image_patch, cache_config.blank_epsilon)
                        has_useful_empty_tissue = tissue_fraction >= cache_config.min_empty_tissue_fraction
                        if has_useful_empty_tissue and not should_retry_empty:
                            break
                        if has_useful_empty_tissue and attempt == cache_config.max_sampling_attempts - 1:
                            break
                        if not should_retry_empty and attempt == cache_config.max_sampling_attempts - 1:
                            break
                    sample_id = f"{case_id}__p{patch_idx:04d}"
                    npz_path = sample_dir / f"{sample_id}.npz"
                    mask_voxels = int(mask_patch.sum())
                    is_empty_patch = mask_voxels == 0
                    if is_empty_patch:
                        if tissue_fraction < cache_config.min_empty_tissue_fraction:
                            skipped_blank_empty_patches += 1
                            update_progress(case_id)
                            continue
                        keep_empty = not cache_config.drop_empty_patches
                        if keep_empty and cache_config.max_empty_fraction is not None:
                            current_total_after_keep = kept_empty_patches + kept_foreground_patches + 1
                            allowed_empty = int(np.floor(cache_config.max_empty_fraction * current_total_after_keep))
                            keep_empty = kept_empty_patches < allowed_empty
                        if not keep_empty:
                            skipped_empty_patches += 1
                            update_progress(case_id)
                            continue
                np_seed_state = np.random.get_state()
                stable_key = f"{case_id}__{patch_idx}".encode("utf-8")
                sample_seed = (cache_config.seed + zlib.crc32(stable_key)) % (2**32 - 1)
                np.random.seed(sample_seed)
                try:
                    targets = make_moe_expert_targets(mask_patch, target_config, target_groups=groups)
                finally:
                    np.random.set_state(np_seed_state)

                if npz_path.exists() and not cache_config.overwrite:
                    raise FileExistsError(f"{npz_path} exists. Use --overwrite to rebuild.")

                packed = pack_targets_for_npz(
                    targets,
                    dense_dtype=cache_config.dense_dtype,
                    include_implicit=target_config.make_implicit_targets,
                )
                packed["mask"] = mask_patch[None].astype(np.uint8, copy=False)
                if cache_config.include_image:
                    packed["image"] = image_patch.astype(dense_dtype, copy=False)
                save_fn = np.savez_compressed if cache_config.compress else np.savez
                save_fn(npz_path, **packed)

                record = {
                    "sample_id": sample_id,
                    "case_id": case_id,
                    "split": cache_config.split_name,
                    "npz_path": str(npz_path.relative_to(output)),
                    "patch_start_zyx": [int(v) for v in start],
                    "patch_size_zyx": [int(v) for v in mask_patch.shape],
                    "spatial_shape_zyx": [int(v) for v in mask_patch.shape],
                    "is_full_case": patch_sampling.patch_size is None,
                    "mask_voxels": int(mask_patch.sum()),
                    "is_empty": int(mask_patch.sum()) == 0,
                    "tissue_fraction": float(image_patch_tissue_fraction(image_patch, cache_config.blank_epsilon)),
                    "num_boxes": int(targets["box"]["boxes"].shape[0]) if "box" in targets else 0,
                    "has_image": cache_config.include_image,
                }
                records.append(record)
                if record["is_empty"]:
                    kept_empty_patches += 1
                else:
                    kept_foreground_patches += 1
                update_progress(case_id)
    finally:
        if progress is not None:
            progress.close()

    write_jsonl(records, output / "samples.jsonl")
    config_record["cache_summary"] = {
        "kept_samples": len(records),
        "kept_foreground_patches": kept_foreground_patches,
        "kept_empty_patches": kept_empty_patches,
        "skipped_empty_patches": skipped_empty_patches,
        "skipped_blank_empty_patches": skipped_blank_empty_patches,
        "kept_empty_fraction": kept_empty_patches / max(len(records), 1),
    }
    (output / "config.json").write_text(json.dumps(config_record, indent=2), encoding="utf-8")
    return records


class MoENnUNetB2NDDataset(Dataset):
    """
    Dataset that loads nnU-Net .b2nd cases and returns MoE-ready patch targets.

    The returned sample has:
        image: Tensor [C,D,H,W]
        targets.normal_seg.seg: [1,D,H,W]
        targets.edge_focus: seg/edge/edge_weight [1,D,H,W]
        targets.soft_edge: center_heatmap/signed_distance/soft_boundary [1,D,H,W]
        targets.box: boxes [N,6], labels [N], roi_prior [1,D,H,W]
        targets.implicit_soft_edge: coords_zyx [N,3] and point targets [N,1]
    """

    def __init__(
        self,
        preprocessed_folder: str | Path,
        case_ids: Iterable[str] | None = None,
        patch_sampling: PatchSamplingConfig | None = None,
        target_config: MoETargetConfig | None = None,
        target_groups: Sequence[str] | None = None,
        seed: int | None = None,
    ):
        self.preprocessed_folder = Path(preprocessed_folder)
        self.case_ids = list(case_ids) if case_ids is not None else list_b2nd_case_ids(self.preprocessed_folder)
        self.patch_sampling = patch_sampling or PatchSamplingConfig()
        self.target_config = target_config or MoETargetConfig()
        self.target_groups = tuple(target_groups or ALL_TARGET_GROUPS)
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.case_ids)

    def __getitem__(self, index: int) -> dict[str, Any]:
        case_id = self.case_ids[index]
        case = load_nnunet_b2nd_case(self.preprocessed_folder, case_id)
        image = case["image"]
        mask = normalize_mask_array(case["mask"], foreground_label=self.target_config.foreground_label)
        start = (0, 0, 0)

        if self.patch_sampling.patch_size is not None:
            start = choose_patch_start_zyx(
                mask,
                self.patch_sampling.patch_size,
                foreground_prob=self.patch_sampling.foreground_prob,
                rng=self.rng,
            )
            image, mask = crop_and_pad_image_mask(image, mask, start, self.patch_sampling.patch_size)

        return {
            "case_id": case_id,
            "image": torch.from_numpy(image.astype(np.float32, copy=False)),
            "mask": torch.from_numpy(mask[None].astype(np.float32, copy=False)),
            "patch_start_zyx": torch.tensor(start, dtype=torch.int64),
            "spatial_shape_zyx": torch.tensor(mask.shape, dtype=torch.int64),
            "properties": case["properties"],
            "targets": make_moe_expert_targets(mask, self.target_config, target_groups=self.target_groups),
        }


class CachedMoEPatchDataset(Dataset):
    """Dataset for patches generated by build_moe_target_cache."""

    def __init__(
        self,
        cache_folder: str | Path,
        split_name: str | None = None,
        preprocessed_folder: str | Path | None = None,
        target_groups: Sequence[str] | None = None,
        load_image_from_cache: bool = True,
        load_image_from_b2nd: bool = False,
    ):
        self.cache_folder = Path(cache_folder)
        self.samples = read_jsonl(self.cache_folder / "samples.jsonl")
        if split_name is not None:
            self.samples = [sample for sample in self.samples if sample.get("split") in {None, split_name}]
        if not self.samples:
            raise FileNotFoundError(f"No samples in {self.cache_folder / 'samples.jsonl'}")

        self.config = json.loads((self.cache_folder / "config.json").read_text(encoding="utf-8"))
        self.preprocessed_folder = Path(preprocessed_folder) if preprocessed_folder is not None else Path(
            self.config["preprocessed_folder"]
        )
        self.load_image_from_cache = load_image_from_cache
        self.load_image_from_b2nd = load_image_from_b2nd
        self.target_groups = tuple(target_groups) if target_groups is not None else None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.samples[index]
        npz_path = Path(record["npz_path"])
        if not npz_path.is_absolute() and not npz_path.is_file():
            npz_path = self.cache_folder / npz_path
        with np.load(npz_path, allow_pickle=False) as npz:
            targets = unpack_targets_from_npz(npz, target_groups=self.target_groups)
            mask = torch.from_numpy(np.asarray(npz["mask"], dtype=np.float32))

            image: Tensor | None = None
            if self.load_image_from_cache and "image" in npz:
                image = torch.from_numpy(np.asarray(npz["image"], dtype=np.float32))

        if image is None and self.load_image_from_b2nd:
            image_np = load_nnunet_b2nd_image(self.preprocessed_folder, record["case_id"])
            spatial_shape = record.get("spatial_shape_zyx", record["patch_size_zyx"])
            image_np = crop_and_pad_image(image_np, record["patch_start_zyx"], spatial_shape)
            image = torch.from_numpy(image_np.astype(np.float32, copy=False))

        sample = {
            "case_id": record["case_id"],
            "sample_id": record["sample_id"],
            "image": image,
            "mask": mask,
            "patch_start_zyx": torch.tensor(record["patch_start_zyx"], dtype=torch.int64),
            "spatial_shape_zyx": torch.tensor(record.get("spatial_shape_zyx", record["patch_size_zyx"]), dtype=torch.int64),
            "properties": {},
            "targets": targets,
        }
        if sample["image"] is None:
            sample.pop("image")
        return sample


def _stack_tensor_dict(samples: Sequence[Mapping[str, Tensor]], keys: Sequence[str]) -> dict[str, Tensor]:
    return {key: torch.stack([sample[key] for sample in samples], dim=0) for key in keys}


def _stack_same_shape(tensors: Sequence[Tensor], name: str) -> Tensor:
    shapes = {tuple(t.shape) for t in tensors}
    if len(shapes) != 1:
        raise ValueError(f"Cannot stack {name} with different shapes {sorted(shapes)}. Use batch_size=1 for full-case cache.")
    return torch.stack(list(tensors), dim=0)


def moe_collate(batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Collate MoE samples while preserving variable-length bbox targets."""

    targets = [sample["targets"] for sample in batch]
    collated: dict[str, Any] = {
        "case_id": [sample["case_id"] for sample in batch],
        "mask": _stack_same_shape([sample["mask"] for sample in batch], "mask"),
        "patch_start_zyx": torch.stack([sample["patch_start_zyx"] for sample in batch], dim=0),
        "spatial_shape_zyx": torch.stack([sample["spatial_shape_zyx"] for sample in batch], dim=0),
        "properties": [sample["properties"] for sample in batch],
        "targets": {},
    }
    if "normal_seg" in targets[0]:
        collated["targets"]["normal_seg"] = _stack_tensor_dict([t["normal_seg"] for t in targets], ["seg"])
    if "edge_focus" in targets[0]:
        collated["targets"]["edge_focus"] = _stack_tensor_dict([t["edge_focus"] for t in targets], ["seg", "edge", "edge_weight"])
    if "soft_edge" in targets[0]:
        collated["targets"]["soft_edge"] = _stack_tensor_dict(
            [t["soft_edge"] for t in targets],
            ["center_heatmap", "signed_distance", "soft_boundary"],
        )
    if "box" in targets[0]:
        collated["targets"]["box"] = {
            "boxes": [t["box"]["boxes"] for t in targets],
            "labels": [t["box"]["labels"] for t in targets],
            "roi_prior": _stack_same_shape([t["box"]["roi_prior"] for t in targets], "box roi_prior"),
            "meta": [t["box"]["meta"] for t in targets],
        }
    if "sample_id" in batch[0]:
        collated["sample_id"] = [sample["sample_id"] for sample in batch]
    if "image" in batch[0]:
        collated["image"] = _stack_same_shape([sample["image"] for sample in batch], "image")

    if "implicit_soft_edge" in targets[0]:
        collated["targets"]["implicit_soft_edge"] = _stack_tensor_dict(
            [t["implicit_soft_edge"] for t in targets],
            ["coords_zyx", "occupancy", "signed_distance", "soft_boundary"],
        )
    return collated


def summarize_targets(sample: Mapping[str, Any]) -> dict[str, Any]:
    targets = sample["targets"]
    summary: dict[str, Any] = {
        "case_id": sample["case_id"],
        "image_shape": list(sample["image"].shape),
        "mask_shape": list(sample["mask"].shape),
        "patch_start_zyx": sample["patch_start_zyx"].tolist(),
    }
    if "normal_seg" in targets:
        summary["normal_seg"] = {"seg_sum": float(targets["normal_seg"]["seg"].sum())}
    if "edge_focus" in targets:
        summary["edge_focus"] = {
            "edge_sum": float(targets["edge_focus"]["edge"].sum()),
            "edge_weight_max": float(targets["edge_focus"]["edge_weight"].max()),
        }
    if "soft_edge" in targets:
        summary["soft_edge"] = {
            "center_heatmap_max": float(targets["soft_edge"]["center_heatmap"].max()),
            "signed_distance_min": float(targets["soft_edge"]["signed_distance"].min()),
            "signed_distance_max": float(targets["soft_edge"]["signed_distance"].max()),
            "soft_boundary_max": float(targets["soft_edge"]["soft_boundary"].max()),
        }
    if "box" in targets:
        summary["box"] = {
            "num_boxes": int(targets["box"]["boxes"].shape[0]),
            "boxes_zyxzyx": targets["box"]["boxes"].cpu().tolist(),
            "roi_prior_max": float(targets["box"]["roi_prior"].max()),
        }
    if "implicit_soft_edge" in targets:
        summary["implicit_soft_edge"] = {
            key: list(value.shape) for key, value in targets["implicit_soft_edge"].items()
        }
    return summary


def _array_summary(arr: np.ndarray) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
    }
    if arr.dtype.kind in {"b", "u", "i", "f"} and arr.size > 0:
        summary.update(
            {
                "min": float(np.min(arr)),
                "max": float(np.max(arr)),
                "sum": float(np.sum(arr, dtype=np.float64)),
            }
        )
    else:
        summary["value"] = str(arr.item()) if arr.shape == () else "non_numeric"
    return summary


def inspect_moe_cache(cache_folder: str | Path, split_name: str | None = None, n: int = 3) -> list[dict[str, Any]]:
    """Print and return summaries for the first n cached samples."""

    cache = Path(cache_folder)
    config_path = cache / "config.json"
    samples_path = cache / "samples.jsonl"
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    if not samples_path.is_file():
        raise FileNotFoundError(samples_path)

    config = json.loads(config_path.read_text(encoding="utf-8"))
    samples = read_jsonl(samples_path)
    if split_name is not None:
        samples = [sample for sample in samples if sample.get("split") in {None, split_name}]
    selected = samples[:n]

    print("===== INSPECT CACHE CONFIG =====")
    print(json.dumps({
        "cache_folder": str(cache),
        "cache_kind": config.get("cache_kind"),
        "target_groups": config.get("target_groups"),
        "case_count": config.get("case_count"),
        "sample_count": len(samples),
        "split_name": split_name,
        "cache_summary": config.get("cache_summary"),
    }, indent=2))

    summaries: list[dict[str, Any]] = []
    print(f"===== INSPECT FIRST {len(selected)} SAMPLES =====")
    for idx, record in enumerate(selected, start=1):
        npz_path = Path(record["npz_path"])
        if not npz_path.is_absolute() and not npz_path.is_file():
            npz_path = cache / npz_path
        item: dict[str, Any] = {
            "index": idx,
            "record": record,
            "npz_path": str(npz_path),
            "npz_size_mb": round(npz_path.stat().st_size / (1024 * 1024), 2),
            "arrays": {},
        }
        with np.load(npz_path, allow_pickle=False) as npz:
            item["keys"] = sorted(npz.files)
            for key in sorted(npz.files):
                item["arrays"][key] = _array_summary(np.asarray(npz[key]))
        summaries.append(item)
        print(json.dumps(item, indent=2))

    if selected:
        print("===== INSPECT DATASET READBACK =====")
        ds = CachedMoEPatchDataset(cache, split_name=split_name, load_image_from_b2nd=True)
        sample = ds[0]
        print(json.dumps(summarize_targets(sample), indent=2))

    return summaries


def _parse_patch_size(value: str | None) -> tuple[int, int, int] | None:
    if value is None or value.lower() in {"none", "full"}:
        return None
    parts = [int(v) for v in value.replace("x", ",").split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("patch size must be D,H,W, for example 128,160,112")
    return tuple(parts)  # type: ignore[return-value]


def _parse_target_groups(value: str) -> tuple[str, ...]:
    if value.lower() in {"all", "*"}:
        return ALL_TARGET_GROUPS
    groups = tuple(part.strip() for part in value.split(",") if part.strip())
    unknown = sorted(set(groups) - set(ALL_TARGET_GROUPS))
    if unknown:
        raise argparse.ArgumentTypeError(f"unknown target groups: {unknown}. Valid: {ALL_TARGET_GROUPS}")
    return groups


def _main() -> None:
    parser = argparse.ArgumentParser(description="Convert binary nnU-Net masks into MoE expert targets.")
    parser.add_argument("--make-splits", action="store_true", help="Create a case-level train/val/test split JSON.")
    parser.add_argument("--build-cache", action="store_true", help="Precompute patch targets to a cache folder.")
    parser.add_argument("--inspect-cache", action="store_true", help="Print summaries for cached samples and exit.")
    parser.add_argument("--inspect-n", type=int, default=3, help="Number of cached samples to inspect.")
    parser.add_argument(
        "--preprocessed-folder",
        type=Path,
        default=Path("data/nnUNetPlans_3d_fullres"),
    )
    parser.add_argument("--cache-folder", type=Path, default=Path("MoE/cache/nnUNetPlans_3d_fullres_moe_targets"))
    parser.add_argument("--splits-json", type=Path, default=Path("MoE/cache/case_splits_80_10_10.json"))
    parser.add_argument("--split", choices=("train", "val", "test", "all"), default="train")
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--overwrite-splits", action="store_true")
    parser.add_argument("--case-id", type=str, default=None)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--patch-size", type=_parse_patch_size, default="128,160,112", help="Use D,H,W or 'full' for whole cases.")
    parser.add_argument("--patches-per-case", type=int, default=1, help="Ignored when --patch-size full.")
    parser.add_argument(
        "--foreground-prob",
        type=float,
        default=0.33,
        help="Probability of sampling a lesion-centered patch. nnU-Net default oversampling is 0.33.",
    )
    parser.add_argument("--drop-empty-patches", action="store_true", help="Skip patches whose lesion mask is all background.")
    parser.add_argument(
        "--max-empty-fraction",
        type=float,
        default=None,
        help="Keep at most this fraction of empty/background patches in the cache, for example 0.2.",
    )
    parser.add_argument(
        "--max-sampling-attempts",
        type=int,
        default=20,
        help="When empty patches are filtered or capped, resample up to this many times before skipping/keeping.",
    )
    parser.add_argument(
        "--min-empty-tissue-fraction",
        type=float,
        default=0.005,
        help="Empty-mask patches are kept only if at least this fraction contains non-blank image content.",
    )
    parser.add_argument(
        "--blank-epsilon",
        type=float,
        default=1e-3,
        help="Intensity tolerance used to detect near-constant blank/background regions in normalized images.",
    )
    parser.add_argument("--implicit-points", type=int, default=2048)
    parser.add_argument("--no-implicit", action="store_true")
    parser.add_argument(
        "--target-groups",
        type=_parse_target_groups,
        default=ALL_TARGET_GROUPS,
        help="Comma list from normal,edge,soft,box,implicit or 'all'. Default: all.",
    )
    parser.add_argument("--include-image", action="store_true", help="Also cache image patches. Faster reads, larger cache.")
    parser.add_argument("--dense-dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--compress", action="store_true", help="Use compressed npz. Smaller cache, slower reads.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--save-sample", type=Path, default=None, help="Optional torch.save output for one converted sample.")
    args = parser.parse_args()

    if args.inspect_cache:
        inspect_moe_cache(args.cache_folder, split_name=None if args.split == "all" else args.split, n=args.inspect_n)
        return

    if args.make_splits:
        splits = load_or_create_case_splits(
            args.preprocessed_folder,
            args.splits_json,
            train_fraction=args.train_fraction,
            val_fraction=args.val_fraction,
            test_fraction=args.test_fraction,
            seed=args.split_seed,
            overwrite=args.overwrite_splits,
        )
        print(f"splits: {args.splits_json}")
        print({key: len(value) for key, value in splits.items()})
        if not args.build_cache:
            return

    if args.case_id is not None:
        case_ids = [args.case_id]
    else:
        if args.splits_json.is_file():
            splits = load_or_create_case_splits(args.preprocessed_folder, args.splits_json)
            if args.split == "all":
                case_ids = splits["train"] + splits["val"] + splits["test"]
            else:
                case_ids = splits[args.split]
        else:
            case_ids = list_b2nd_case_ids(args.preprocessed_folder)
        if args.max_cases is not None:
            case_ids = case_ids[: args.max_cases]

    target_config = MoETargetConfig(
        implicit_num_points=args.implicit_points,
        make_implicit_targets=not args.no_implicit,
    )
    patch_sampling = PatchSamplingConfig(args.patch_size, foreground_prob=args.foreground_prob)

    if args.build_cache:
        if args.split == "all":
            raise ValueError("Use --split train, --split val or --split test for --build-cache; build them separately.")
        if args.patch_size is None and args.patches_per_case != 1:
            print("--patch-size full uses one sample per case; ignoring --patches-per-case.")
        records = build_moe_target_cache(
            args.preprocessed_folder,
            cache_config=CacheBuildConfig(
                output_folder=args.cache_folder,
                patches_per_case=args.patches_per_case,
                include_image=args.include_image,
                dense_dtype=args.dense_dtype,
                compress=args.compress,
                overwrite=args.overwrite,
                seed=0,
                split_name=args.split,
                drop_empty_patches=args.drop_empty_patches,
                max_empty_fraction=args.max_empty_fraction,
                max_sampling_attempts=args.max_sampling_attempts,
                min_empty_tissue_fraction=args.min_empty_tissue_fraction,
                blank_epsilon=args.blank_epsilon,
            ),
            patch_sampling=patch_sampling,
            target_config=target_config,
            case_ids=case_ids,
            target_groups=args.target_groups,
        )
        total_boxes = sum(int(r["num_boxes"]) for r in records)
        total_mask_voxels = sum(int(r["mask_voxels"]) for r in records)
        print(f"cache: {args.cache_folder}")
        print(f"samples: {len(records)}")
        print(f"foreground samples: {sum(1 for r in records if not r.get('is_empty', False))}")
        print(f"empty samples: {sum(1 for r in records if r.get('is_empty', False))}")
        print(f"total boxes: {total_boxes}")
        print(f"total mask voxels in cached patches: {total_mask_voxels}")
        return

    case_ids = case_ids[:1]
    dataset = MoENnUNetB2NDDataset(
        args.preprocessed_folder,
        case_ids=case_ids,
        patch_sampling=patch_sampling,
        target_config=target_config,
        target_groups=args.target_groups,
        seed=0,
    )
    sample = dataset[0]
    print(json.dumps(summarize_targets(sample), indent=2))

    if args.save_sample is not None:
        args.save_sample.parent.mkdir(parents=True, exist_ok=True)
        torch.save(sample, args.save_sample)
        print(f"saved: {args.save_sample}")


if __name__ == "__main__":
    _main()

