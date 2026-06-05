"""
Windows-friendly MONAI 3D RetinaNet bbox expert utilities.

This file intentionally depends on the installed MONAI package instead of
cloning MONAI tutorials or copying MONAI source code.

Typical use in the MoE pipeline:
    CT / nnU-Net patch -> RetinaNet bbox logits -> decoded boxes -> ROI prior
    ROI prior is then passed as one input channel to the gated fusion network.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

try:
    from monai.apps.detection.networks.retinanet_network import RetinaNet, resnet_fpn_feature_extractor
    from monai.networks.nets import resnet
except ImportError:  # pragma: no cover - checked lazily when building RetinaNet.
    RetinaNet = None
    resnet_fpn_feature_extractor = None
    resnet = None


@dataclass(frozen=True)
class RetinaNet3DConfig:
    """Small config for a 3D RetinaNet bbox expert."""

    in_channels: int = 1
    num_classes: int = 1
    num_anchors: int = 4
    backbone: str = "resnet18"
    returned_layers: tuple[int, ...] = (1, 2, 3)
    conv1_t_stride: tuple[int, int, int] = (2, 2, 1)
    conv1_t_size: tuple[int, int, int] = (7, 7, 7)


def _retinanet_backbone_spec(name: str) -> tuple[type[nn.Module], list[int]]:
    if resnet is None:
        raise ImportError("MONAI resnet module is required for RetinaNet backbone construction.")
    specs = {
        "resnet18": (resnet.ResNetBlock, [2, 2, 2, 2]),
        "resnet34": (resnet.ResNetBlock, [3, 4, 6, 3]),
        "resnet50": (resnet.ResNetBottleneck, [3, 4, 6, 3]),
    }
    key = name.lower()
    if key not in specs:
        raise ValueError(f"Unsupported RetinaNet backbone {name!r}. Use one of {tuple(specs)}.")
    return specs[key]


def build_retinanet_3d(config: RetinaNet3DConfig | None = None) -> RetinaNet:
    """
    Build a MONAI 3D RetinaNet network.

    This only constructs the raw network. Full detection training/inference still
    needs anchors, matching, losses, NMS and sliding-window inference, which MONAI
    provides through its detection utilities.
    """

    if RetinaNet is None or resnet_fpn_feature_extractor is None or resnet is None:
        raise ImportError(
            "MONAI detection modules are required for build_retinanet_3d. Run this "
            "with the python310 environment where MONAI is installed, for example: "
            r"D:\anaconda\envs\python310\python.exe MoE\box\monai_bbox_expert.py --smoke-test"
        )

    cfg = config or RetinaNet3DConfig()
    block, layers = _retinanet_backbone_spec(cfg.backbone)
    backbone = resnet.ResNet(
        spatial_dims=3,
        block=block,
        layers=layers,
        block_inplanes=resnet.get_inplanes(),
        n_input_channels=cfg.in_channels,
        conv1_t_stride=cfg.conv1_t_stride,
        conv1_t_size=cfg.conv1_t_size,
    )
    feature_extractor = resnet_fpn_feature_extractor(
        backbone=backbone,
        spatial_dims=3,
        pretrained_backbone=False,
        trainable_backbone_layers=None,
        returned_layers=cfg.returned_layers,
    )
    size_divisible = tuple(2 * s * 2 ** max(cfg.returned_layers) for s in cfg.conv1_t_stride)
    return RetinaNet(
        spatial_dims=3,
        num_classes=cfg.num_classes,
        num_anchors=cfg.num_anchors,
        feature_extractor=feature_extractor,
        size_divisible=size_divisible,
    )


def _as_binary_mask(mask: Tensor, foreground_label: int | None = None) -> Tensor:
    if foreground_label is None:
        return mask > 0
    return mask == foreground_label


def mask_to_boxes_3d(mask: Tensor, foreground_label: int | None = None) -> Tensor:
    """
    Convert a semantic or instance lesion mask to voxel-space 3D boxes.

    Args:
        mask: Tensor shaped [D, H, W], [1, D, H, W], or [B, 1, D, H, W].
            For a semantic mask, all foreground voxels become one box. For an
            instance mask, pass foreground_label per instance, or call this per
            connected component after preprocessing.
        foreground_label: Optional label value to isolate.

    Returns:
        Tensor shaped [N, 6] in z1, y1, x1, z2, y2, x2 order, where z2/y2/x2
        are exclusive upper bounds.
    """

    if mask.ndim == 5:
        if mask.shape[0] != 1 or mask.shape[1] != 1:
            raise ValueError("mask_to_boxes_3d expects a single mask, got shape " + str(tuple(mask.shape)))
        mask_3d = mask[0, 0]
    elif mask.ndim == 4:
        if mask.shape[0] != 1:
            raise ValueError("mask_to_boxes_3d expects shape [1, D, H, W], got " + str(tuple(mask.shape)))
        mask_3d = mask[0]
    elif mask.ndim == 3:
        mask_3d = mask
    else:
        raise ValueError("Expected mask with 3, 4, or 5 dims, got " + str(mask.ndim))

    foreground = _as_binary_mask(mask_3d, foreground_label)
    coords = foreground.nonzero(as_tuple=False)
    if coords.numel() == 0:
        return torch.empty((0, 6), dtype=torch.float32, device=mask.device)

    mins = coords.min(dim=0).values
    maxs = coords.max(dim=0).values + 1
    return torch.cat([mins, maxs], dim=0).to(dtype=torch.float32).unsqueeze(0)


def masks_to_instance_boxes_3d(mask: Tensor, labels: Iterable[int] | None = None) -> Tensor:
    """
    Convert an instance-labeled 3D mask to one box per instance label.

    This does not run connected components. It assumes different instances
    already have different positive integer ids.
    """

    if mask.ndim == 5:
        mask_3d = mask[0, 0]
    elif mask.ndim == 4:
        mask_3d = mask[0]
    elif mask.ndim == 3:
        mask_3d = mask
    else:
        raise ValueError("Expected mask with 3, 4, or 5 dims, got " + str(mask.ndim))

    if labels is None:
        labels_tensor = torch.unique(mask_3d)
        labels_list = [int(v.item()) for v in labels_tensor if int(v.item()) != 0]
    else:
        labels_list = list(labels)

    boxes = [mask_to_boxes_3d(mask_3d, foreground_label=label) for label in labels_list]
    boxes = [box for box in boxes if box.numel() > 0]
    if not boxes:
        return torch.empty((0, 6), dtype=torch.float32, device=mask.device)
    return torch.cat(boxes, dim=0)


def _load_b2nd_array(path: str | Path) -> np.ndarray:
    """Load an nnU-Net preprocessed .b2nd array into memory."""

    try:
        import blosc2
    except ImportError as exc:
        raise ImportError(
            "Reading nnU-Net .b2nd files requires blosc2. Run this with the same "
            "environment used by nnU-Net preprocessing, for example "
            r"D:\anaconda\envs\python310\python.exe MoE\box\monai_bbox_expert.py --build-boxes ..."
        ) from exc

    arr = blosc2.open(urlpath=str(path), mode="r")
    return np.asarray(arr[:])


def _load_pickle(path: str | Path) -> Any:
    import pickle

    with open(path, "rb") as f:
        return pickle.load(f)


def _normalise_seg_array(seg: np.ndarray) -> np.ndarray:
    """
    Convert nnU-Net seg arrays to [X, Y, Z].

    Preprocessed nnU-Net segmentations are usually [1, X, Y, Z]. This helper
    accepts both [1, ...] and raw 3D arrays.
    """

    seg = np.asarray(seg)
    if seg.ndim == 4:
        if seg.shape[0] != 1:
            raise ValueError(f"Expected one segmentation channel, got shape {seg.shape}")
        seg = seg[0]
    if seg.ndim != 3:
        raise ValueError(f"Expected 3D segmentation after channel removal, got shape {seg.shape}")
    return seg


def _component_slices_to_box_zyx(slc: tuple[slice, slice, slice], margin: int, shape: Sequence[int]) -> list[int]:
    z1 = max(int(slc[0].start) - margin, 0)
    y1 = max(int(slc[1].start) - margin, 0)
    x1 = max(int(slc[2].start) - margin, 0)
    z2 = min(int(slc[0].stop) + margin, int(shape[0]))
    y2 = min(int(slc[1].stop) + margin, int(shape[1]))
    x2 = min(int(slc[2].stop) + margin, int(shape[2]))
    return [z1, y1, x1, z2, y2, x2]


def boxes_xyz_to_zyx(boxes: Tensor | np.ndarray) -> Tensor:
    """
    Convert [x1, y1, z1, x2, y2, z2] boxes to [z1, y1, x1, z2, y2, x2].

    The latter is the order expected by boxes_to_roi_prior because PyTorch
    volume tensors are indexed as [D, H, W].
    """

    boxes_t = torch.as_tensor(boxes, dtype=torch.float32)
    if boxes_t.numel() == 0:
        return boxes_t.reshape(0, 6)
    return boxes_t[:, [2, 1, 0, 5, 4, 3]]


def boxes_zyx_to_xyz(boxes: Tensor | np.ndarray) -> Tensor:
    """Convert [z1, y1, x1, z2, y2, x2] boxes to [x1, y1, z1, x2, y2, z2]."""

    boxes_t = torch.as_tensor(boxes, dtype=torch.float32)
    if boxes_t.numel() == 0:
        return boxes_t.reshape(0, 6)
    return boxes_t[:, [2, 1, 0, 5, 4, 3]]


def mask_to_component_boxes_3d_np(
    mask: np.ndarray,
    foreground_label: int | None = 1,
    min_voxels: int = 1,
    margin: int = 0,
    connectivity: int = 26,
) -> list[dict[str, Any]]:
    """
    Convert a 3D lesion mask to connected-component boxes in nnU-Net voxel space.

    Args:
        mask: 3D segmentation array in nnU-Net preprocessed tensor axis order,
            or [1, dim0, dim1, dim2].
        foreground_label: Label value to box. None means all labels > 0.
        min_voxels: Drop tiny connected components smaller than this.
        margin: Optional voxel margin added to every side.
        connectivity: 6, 18 or 26 for 3D connected components.

    Returns:
        A list of dictionaries. Each box uses exclusive upper bounds. The
        ``box_zyxzyx`` field follows the nnU-Net array axis order directly
        (axis0, axis1, axis2) and can be passed to
        ``boxes_to_roi_prior(boxes, seg.shape)``.
    """

    from scipy import ndimage

    seg = _normalise_seg_array(mask)
    foreground = seg > 0 if foreground_label is None else seg == foreground_label
    if not foreground.any():
        return []

    if connectivity not in (6, 18, 26):
        raise ValueError(f"connectivity must be one of 6, 18, 26, got {connectivity}")
    rank = {6: 1, 18: 2, 26: 3}[connectivity]
    structure = ndimage.generate_binary_structure(3, rank)
    labeled, num_components = ndimage.label(foreground, structure=structure)
    objects = ndimage.find_objects(labeled)

    boxes: list[dict[str, Any]] = []
    for component_id in range(1, num_components + 1):
        slc = objects[component_id - 1]
        if slc is None:
            continue
        voxel_count = int(np.count_nonzero(labeled[slc] == component_id))
        if voxel_count < min_voxels:
            continue
        box_zyxzyx = _component_slices_to_box_zyx(slc, margin=margin, shape=seg.shape)
        z1, y1, x1, z2, y2, x2 = box_zyxzyx
        boxes.append(
            {
                "label": int(foreground_label or 1),
                "component_id": int(component_id),
                "voxel_count": voxel_count,
                "box_zyxzyx": box_zyxzyx,
                "box_xyzxyz": [x1, y1, z1, x2, y2, z2],
            }
        )
    return boxes


def nnunet_case_seg_to_boxes(
    seg_b2nd_path: str | Path,
    foreground_label: int | None = 1,
    min_voxels: int = 1,
    margin: int = 0,
    connectivity: int = 26,
    properties_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Build connected-component boxes for one nnU-Net preprocessed ``*_seg.b2nd``.

    The returned coordinates live in the same preprocessed voxel grid as the
    b2nd segmentation. They are suitable for RetinaNet training targets after
    matching the input image from the same nnUNetPlans folder.
    """

    seg_path = Path(seg_b2nd_path)
    if not seg_path.name.endswith("_seg.b2nd"):
        raise ValueError(f"Expected a *_seg.b2nd file, got {seg_path}")

    seg = _normalise_seg_array(_load_b2nd_array(seg_path))
    case_id = seg_path.name[: -len("_seg.b2nd")]
    boxes = mask_to_component_boxes_3d_np(
        seg,
        foreground_label=foreground_label,
        min_voxels=min_voxels,
        margin=margin,
        connectivity=connectivity,
    )

    record: dict[str, Any] = {
        "case_id": case_id,
        "seg_path": str(seg_path),
        "spatial_shape_zyx": [int(v) for v in seg.shape],
        "foreground_label": None if foreground_label is None else int(foreground_label),
        "num_boxes": len(boxes),
        "boxes": boxes,
    }

    if properties_path is None:
        candidate = seg_path.with_name(case_id + ".pkl")
        properties_path = candidate if candidate.exists() else None
    if properties_path is not None:
        props = _load_pickle(properties_path)
        for key in ("spacing", "shape_before_cropping", "bbox_used_for_cropping", "shape_after_cropping_and_before_resampling"):
            if key in props:
                record[key] = np.asarray(props[key]).tolist()

    return record


def build_nnunet_preprocessed_boxes(
    preprocessed_folder: str | Path,
    output_path: str | Path,
    foreground_label: int | None = 1,
    min_voxels: int = 1,
    margin: int = 0,
    connectivity: int = 26,
    max_cases: int | None = None,
    progress_every: int = 0,
) -> list[dict[str, Any]]:
    """
    Build bbox annotations for every ``*_seg.b2nd`` in an nnU-Net plans folder.

    Writes JSON Lines by default. If ``output_path`` ends with ``.json``, a JSON
    list is written instead.
    """

    folder = Path(preprocessed_folder)
    seg_files = sorted(folder.glob("*_seg.b2nd"))
    if max_cases is not None:
        seg_files = seg_files[:max_cases]
    if not seg_files:
        raise FileNotFoundError(f"No *_seg.b2nd files found in {folder}")

    records = []
    for idx, seg_file in enumerate(seg_files, start=1):
        records.append(
            nnunet_case_seg_to_boxes(
                seg_file,
                foreground_label=foreground_label,
                min_voxels=min_voxels,
                margin=margin,
                connectivity=connectivity,
            )
        )
        if progress_every > 0 and (idx == 1 or idx == len(seg_files) or idx % progress_every == 0):
            print(f"processed {idx}/{len(seg_files)}: {seg_file.name}")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() == ".json":
        output.write_text(json.dumps(records, indent=2), encoding="utf-8")
    else:
        with output.open("w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=True) + "\n")
    return records


def boxes_to_roi_prior(
    boxes: Tensor,
    spatial_shape: Sequence[int],
    scores: Tensor | None = None,
    mode: str = "box",
    sigma_scale: float = 0.25,
    device: torch.device | str | None = None,
) -> Tensor:
    """
    Rasterize boxes into a [1, D, H, W] ROI prior for gated MoE fusion.

    Args:
        boxes: Tensor [N, 6] in z1, y1, x1, z2, y2, x2 voxel coordinates.
        spatial_shape: D, H, W.
        scores: Optional [N] confidence scores. Defaults to 1 for every box.
        mode: "box" fills each box uniformly; "gaussian" creates a soft center prior.
        sigma_scale: Gaussian sigma as a fraction of box size.
        device: Optional output device.
    """

    if len(spatial_shape) != 3:
        raise ValueError("spatial_shape must be [D, H, W]")

    out_device = device or boxes.device
    prior = torch.zeros((1, *map(int, spatial_shape)), dtype=torch.float32, device=out_device)
    if boxes.numel() == 0:
        return prior

    boxes = boxes.to(device=out_device, dtype=torch.float32)
    if scores is None:
        scores = torch.ones((boxes.shape[0],), dtype=torch.float32, device=out_device)
    else:
        scores = scores.to(device=out_device, dtype=torch.float32)

    d, h, w = map(int, spatial_shape)
    for box, score in zip(boxes, scores, strict=True):
        z1, y1, x1, z2, y2, x2 = [int(round(float(v))) for v in box]
        z1, y1, x1 = max(z1, 0), max(y1, 0), max(x1, 0)
        z2, y2, x2 = min(z2, d), min(y2, h), min(x2, w)
        if z2 <= z1 or y2 <= y1 or x2 <= x1:
            continue

        if mode == "box":
            prior[:, z1:z2, y1:y2, x1:x2] = torch.maximum(
                prior[:, z1:z2, y1:y2, x1:x2],
                score.reshape(1, 1, 1, 1),
            )
        elif mode == "gaussian":
            zz, yy, xx = torch.meshgrid(
                torch.arange(z1, z2, device=out_device),
                torch.arange(y1, y2, device=out_device),
                torch.arange(x1, x2, device=out_device),
                indexing="ij",
            )
            center = torch.tensor(
                [(z1 + z2 - 1) / 2.0, (y1 + y2 - 1) / 2.0, (x1 + x2 - 1) / 2.0],
                dtype=torch.float32,
                device=out_device,
            )
            size = torch.tensor([z2 - z1, y2 - y1, x2 - x1], dtype=torch.float32, device=out_device).clamp_min(1.0)
            sigma = (size * sigma_scale).clamp_min(1.0)
            dist = (
                ((zz.float() - center[0]) / sigma[0]) ** 2
                + ((yy.float() - center[1]) / sigma[1]) ** 2
                + ((xx.float() - center[2]) / sigma[2]) ** 2
            )
            patch = score * torch.exp(-0.5 * dist)
            prior[:, z1:z2, y1:y2, x1:x2] = torch.maximum(prior[:, z1:z2, y1:y2, x1:x2], patch.unsqueeze(0))
        else:
            raise ValueError("mode must be 'box' or 'gaussian', got " + repr(mode))

    return prior.clamp_(0.0, 1.0)


class RetinaNetBBoxExpert(nn.Module):
    """
    Thin local wrapper around MONAI's 3D RetinaNet network.

    Forward returns raw MONAI head maps. Decoding to final boxes should use
    MONAI detection post-processing or your training script's box coder.
    """

    def __init__(self, config: RetinaNet3DConfig | None = None):
        super().__init__()
        self.network = build_retinanet_3d(config)

    def forward(self, image: Tensor) -> dict[str, list[Tensor]]:
        return self.network(image)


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


class DenseROIPriorBoxExpert3D(nn.Module):
    """
    Coarse dense ROI-prior box expert.

    The downstream MoE only needs a spatial ROI prior from the box branch, not
    another fine segmentation map. This module therefore predicts the ROI prior
    at 1/4 input resolution and upsamples it for the existing gated-fusion
    interface. Training loss should use the low-resolution logits when present.
    """

    def __init__(self, in_channels: int = 1, base_channels: int = 24, coarse_stride: int = 4):
        super().__init__()
        if coarse_stride != 4:
            raise ValueError("DenseROIPriorBoxExpert3D currently supports coarse_stride=4 only.")
        self.coarse_stride = coarse_stride
        self.enc1 = ConvBlock3D(in_channels, base_channels)
        self.enc2 = ConvBlock3D(base_channels, base_channels * 2)
        self.enc3 = ConvBlock3D(base_channels * 2, base_channels * 4)
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
        self.context = ConvBlock3D(base_channels * 4, base_channels * 4)
        self.prior_head = nn.Conv3d(base_channels * 4, 1, kernel_size=1)

    def forward(self, image: Tensor) -> dict[str, Tensor]:
        x1 = self.enc1(image)
        x2 = self.enc2(self.pool(x1))
        x3 = self.context(self.enc3(self.pool(x2)))

        lowres_logits = self.prior_head(x3)
        prior_logits = F.interpolate(lowres_logits, size=image.shape[2:], mode="trilinear", align_corners=False)
        return {
            "roi_prior_lowres_logits": lowres_logits,
            "roi_prior_lowres": torch.sigmoid(lowres_logits),
            "roi_prior_logits": prior_logits,
            "roi_prior": torch.sigmoid(prior_logits),
        }


class DenseROIPriorLoss(nn.Module):
    """BCE + soft Dice loss for the coarse ROI-prior box expert."""

    def __init__(self, bce_weight: float = 1.0, dice_weight: float = 0.5, fullres_aux_weight: float = 0.0):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.fullres_aux_weight = fullres_aux_weight

    @staticmethod
    def _resize_target(target: Tensor, spatial_shape: Sequence[int]) -> Tensor:
        if target.shape[2:] == tuple(spatial_shape):
            return target
        return F.interpolate(target, size=tuple(spatial_shape), mode="trilinear", align_corners=False)

    def _loss_from_logits(self, logits: Tensor, target: Tensor, eps: float) -> Tensor:
        target = self._resize_target(target, logits.shape[2:]).to(device=logits.device, dtype=logits.dtype)
        prob = torch.sigmoid(logits)
        reduce_dims = tuple(range(2, logits.ndim))
        intersection = (prob * target).sum(dim=reduce_dims)
        denominator = prob.sum(dim=reduce_dims) + target.sum(dim=reduce_dims)
        dice_loss = 1.0 - ((2.0 * intersection + eps) / (denominator + eps)).mean()
        bce_loss = F.binary_cross_entropy_with_logits(logits, target)
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss

    def forward(self, outputs: Mapping[str, Tensor], target_roi_prior: Tensor, eps: float = 1e-6) -> Tensor:
        target = target_roi_prior.float()
        if "roi_prior_lowres_logits" in outputs:
            loss = self._loss_from_logits(outputs["roi_prior_lowres_logits"], target, eps)
            if self.fullres_aux_weight > 0.0:
                loss = loss + self.fullres_aux_weight * self._loss_from_logits(outputs["roi_prior_logits"], target, eps)
            return loss
        return self._loss_from_logits(outputs["roi_prior_logits"], target, eps)


def _smoke_test() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RetinaNetBBoxExpert().to(device).eval()
    image = torch.randn(1, 1, 64, 64, 64, device=device)
    with torch.no_grad():
        outputs = model(image)

    print("device:", device)
    print("classification maps:", [tuple(t.shape) for t in outputs["classification"]])
    print("box regression maps:", [tuple(t.shape) for t in outputs["box_regression"]])

    mask = torch.zeros((64, 64, 64), device=device)
    mask[20:36, 18:42, 22:48] = 1
    boxes = mask_to_boxes_3d(mask)
    prior = boxes_to_roi_prior(boxes, mask.shape, mode="gaussian")
    print("boxes:", boxes.detach().cpu().tolist())
    print("roi prior:", tuple(prior.shape), float(prior.max()), float(prior.sum()))

    dense_model = DenseROIPriorBoxExpert3D().to(device).eval()
    with torch.no_grad():
        dense_outputs = dense_model(image)
    dense_loss = DenseROIPriorLoss()(dense_outputs, prior.unsqueeze(0))
    print("dense roi prior:", {key: tuple(value.shape) for key, value in dense_outputs.items()})
    print("dense roi prior loss:", float(dense_loss.detach().cpu()))


def _parse_label(value: str) -> int | None:
    if value.lower() in {"none", "all", "foreground"}:
        return None
    return int(value)


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="MONAI 3D RetinaNet bbox expert utilities and nnU-Net b2nd box generation."
    )
    parser.add_argument("--smoke-test", action="store_true", help="Run RetinaNet and ROI prior smoke tests.")
    parser.add_argument("--build-boxes", action="store_true", help="Build boxes from nnU-Net preprocessed *_seg.b2nd files.")
    parser.add_argument(
        "--preprocessed-folder",
        type=Path,
        default=Path("data/nnUNetPlans_3d_fullres"),
        help="Folder containing nnU-Net preprocessed .b2nd/.pkl files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("MoE/box/nnunet_bbox_annotations_3d_fullres.jsonl"),
        help="Output annotation path. Use .json for one JSON list; any other suffix writes JSONL.",
    )
    parser.add_argument(
        "--label",
        type=_parse_label,
        default=1,
        help="Segmentation label to box. Use 'all' to box all labels > 0.",
    )
    parser.add_argument("--min-voxels", type=int, default=1, help="Drop connected components smaller than this.")
    parser.add_argument("--margin", type=int, default=0, help="Voxel margin added to every side of each box.")
    parser.add_argument("--connectivity", type=int, choices=(6, 18, 26), default=26, help="3D connected-component connectivity.")
    parser.add_argument("--max-cases", type=int, default=None, help="Optional limit for quick checks.")
    parser.add_argument("--progress-every", type=int, default=50, help="Print progress every N cases when building boxes.")
    args = parser.parse_args()

    if args.build_boxes:
        records = build_nnunet_preprocessed_boxes(
            preprocessed_folder=args.preprocessed_folder,
            output_path=args.output,
            foreground_label=args.label,
            min_voxels=args.min_voxels,
            margin=args.margin,
            connectivity=args.connectivity,
            max_cases=args.max_cases,
            progress_every=args.progress_every,
        )
        total_boxes = sum(int(r["num_boxes"]) for r in records)
        non_empty = sum(1 for r in records if int(r["num_boxes"]) > 0)
        print(f"wrote: {args.output}")
        print(f"cases: {len(records)}")
        print(f"cases with boxes: {non_empty}")
        print(f"total boxes: {total_boxes}")
        return

    # Preserve the original behavior when the file is run without arguments.
    _smoke_test()


if __name__ == "__main__":
    _main()

