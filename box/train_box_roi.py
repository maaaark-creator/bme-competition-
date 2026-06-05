from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.amp import GradScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from MoE.box.monai_bbox_expert import (
    DenseROIPriorBoxExpert3D,
    DenseROIPriorLoss,
    RetinaNet3DConfig,
    boxes_to_roi_prior,
    build_retinanet_3d,
)
from MoE.train_common import (
    EpochTimer,
    append_jsonl,
    autocast_context,
    barrier,
    binary_confusion_from_prob,
    build_optimizer,
    build_poly_scheduler,
    cleanup_distributed,
    configure_torch,
    count_parameters,
    current_lr,
    init_distributed,
    is_main_process,
    load_checkpoint,
    make_cached_dataloader,
    maybe_compile,
    merge_confusion,
    metrics_from_confusion,
    move_to_device,
    save_checkpoint,
    set_seed,
    soft_dice_stats_from_prob,
    unwrap_model,
    write_json,
)


def _parse_anchor_shapes(value: str) -> tuple[tuple[float, float, float], ...]:
    shapes: list[tuple[float, float, float]] = []
    for chunk in value.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = [float(v.strip()) for v in chunk.split(",") if v.strip()]
        if len(parts) != 3:
            raise argparse.ArgumentTypeError("anchor shapes must be 'x,y,z;x,y,z;...', got " + repr(value))
        shapes.append((parts[0], parts[1], parts[2]))
    if not shapes:
        raise argparse.ArgumentTypeError("at least one anchor shape is required")
    return tuple(shapes)


def _parse_float_tuple(value: str) -> tuple[float, ...]:
    items = tuple(float(v.strip()) for v in value.split(",") if v.strip())
    if not items:
        raise argparse.ArgumentTypeError("expected comma-separated numbers")
    return items


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the MONAI RetinaNet box expert or dense ROI fallback.")
    parser.add_argument("--train-cache", type=Path, default=Path("MoE/cache/patch_train"))
    parser.add_argument("--val-cache", type=Path, default=Path("MoE/cache/patch_val"))
    parser.add_argument("--output-dir", type=Path, default=Path("MoE/box/runs/retinanet_300ep"))
    parser.add_argument("--mode", choices=("retinanet", "dense_roi"), default="retinanet")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--optimizer", choices=("sgd", "adamw"), default="adamw")
    parser.add_argument("--momentum", type=float, default=0.99)

    parser.add_argument("--backbone", choices=("resnet18", "resnet34", "resnet50"), default="resnet18")
    parser.add_argument(
        "--anchor-shapes",
        type=_parse_anchor_shapes,
        default=_parse_anchor_shapes("4,4,4;8,8,8;16,16,16;32,32,32"),
        help="RetinaNet base anchor shapes in MONAI xyz order, format 'x,y,z;x,y,z;...'.",
    )
    parser.add_argument(
        "--feature-map-scales",
        type=_parse_float_tuple,
        default=(1.0, 2.0, 4.0, 8.0),
        help="Anchor scales for each FPN level.",
    )
    parser.add_argument("--matcher", choices=("atss", "regular"), default="atss")
    parser.add_argument("--atss-num-candidates", type=int, default=4)
    parser.add_argument("--atss-center-in-gt", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--fg-iou-thresh", type=float, default=0.3)
    parser.add_argument("--bg-iou-thresh", type=float, default=0.1)
    parser.add_argument("--score-thresh", type=float, default=0.05)
    parser.add_argument("--topk-candidates-per-level", type=int, default=1000)
    parser.add_argument("--nms-thresh", type=float, default=0.2)
    parser.add_argument("--detections-per-img", type=int, default=20)
    parser.add_argument("--eval-score-thresh", type=float, default=0.10)
    parser.add_argument("--roi-prior-mode", choices=("box", "gaussian"), default="gaussian")
    parser.add_argument("--roi-prior-sigma-scale", type=float, default=0.25)

    parser.add_argument("--base-channels", type=int, default=24)
    parser.add_argument("--bce-weight", type=float, default=1.0)
    parser.add_argument("--dice-weight", type=float, default=0.5)
    parser.add_argument("--fullres-aux-weight", type=float, default=0.0)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--val-every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def build_retinanet_detector(args: argparse.Namespace) -> torch.nn.Module:
    try:
        from monai.apps.detection.networks.retinanet_detector import RetinaNetDetector
        from monai.apps.detection.utils.anchor_utils import AnchorGeneratorWithAnchorShape
        from monai.losses import FocalLoss
    except ImportError as exc:
        raise ImportError(
            "Training --mode retinanet requires MONAI detection modules. "
            "Run in your python310/nnU-Net environment with monai installed."
        ) from exc

    config = RetinaNet3DConfig(num_anchors=len(args.anchor_shapes), backbone=args.backbone)
    network = build_retinanet_3d(config)
    anchor_generator = AnchorGeneratorWithAnchorShape(
        feature_map_scales=args.feature_map_scales,
        base_anchor_shapes=args.anchor_shapes,
    )
    detector = RetinaNetDetector(network=network, anchor_generator=anchor_generator)
    detector.set_cls_loss(FocalLoss(reduction="mean", gamma=2.0))
    if args.matcher == "atss":
        detector.set_atss_matcher(num_candidates=args.atss_num_candidates, center_in_gt=args.atss_center_in_gt)
    else:
        detector.set_regular_matcher(
            fg_iou_thresh=args.fg_iou_thresh,
            bg_iou_thresh=args.bg_iou_thresh,
            allow_low_quality_matches=True,
        )
    detector.set_box_selector_parameters(
        score_thresh=args.score_thresh,
        topk_candidates_per_level=args.topk_candidates_per_level,
        nms_thresh=args.nms_thresh,
        detections_per_img=args.detections_per_img,
        apply_sigmoid=True,
    )
    return detector


def _box_tensor(value: torch.Tensor, device: torch.device) -> torch.Tensor:
    boxes = value.to(device=device, dtype=torch.float32, non_blocking=True)
    if boxes.numel() == 0:
        return boxes.reshape(0, 6)
    return boxes.reshape(-1, 6)


def make_retinanet_targets(box_target: Mapping[str, Any], device: torch.device) -> list[dict[str, torch.Tensor]]:
    targets: list[dict[str, torch.Tensor]] = []
    boxes_list = box_target["boxes"]
    if not isinstance(boxes_list, list):
        boxes_list = list(boxes_list)
    for boxes_zyx in boxes_list:
        boxes_detector = _box_tensor(boxes_zyx, device).to(device=device, dtype=torch.float32)
        # AnchorGeneratorWithAnchorShape defaults to indexing="ij", so detector coordinates
        # follow the input tensor axes. Our cached boxes are already [axis0, axis1, axis2,
        # axis0max, axis1max, axis2max] for image tensors shaped [B,C,D,H,W].
        # MONAI RetinaNet labels are foreground class indices. Single lesion class is index 0.
        labels = torch.zeros((boxes_detector.shape[0],), dtype=torch.long, device=device)
        targets.append({"boxes": boxes_detector, "labels": labels})
    return targets


def _prediction_scores(det: Mapping[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    if "labels_scores" in det:
        return det["labels_scores"].to(device=device, dtype=torch.float32)
    if "scores" in det:
        return det["scores"].to(device=device, dtype=torch.float32)
    boxes = det.get("boxes")
    n = 0 if boxes is None else int(boxes.shape[0])
    return torch.ones((n,), dtype=torch.float32, device=device)


def detections_to_roi_prior(
    detections: Sequence[Mapping[str, torch.Tensor]],
    spatial_shape: Sequence[int],
    device: torch.device,
    score_thresh: float,
    mode: str,
    sigma_scale: float,
) -> torch.Tensor:
    priors = []
    for det in detections:
        boxes_xyz = det.get("boxes")
        if boxes_xyz is None or boxes_xyz.numel() == 0:
            boxes_zyx = torch.empty((0, 6), dtype=torch.float32, device=device)
            scores = torch.empty((0,), dtype=torch.float32, device=device)
        else:
            boxes_detector = boxes_xyz.to(device=device, dtype=torch.float32).reshape(-1, 6)
            scores = _prediction_scores(det, device)
            keep = scores >= score_thresh
            boxes_zyx = boxes_detector[keep].to(device=device, dtype=torch.float32)
            scores = scores[keep]
        priors.append(
            boxes_to_roi_prior(
                boxes_zyx,
                spatial_shape=spatial_shape,
                scores=scores,
                mode=mode,
                sigma_scale=sigma_scale,
                device=device,
            )
        )
    return torch.stack(priors, dim=0)


def _box_iou_tensor(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    from monai.data.box_utils import box_iou

    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return torch.zeros((boxes1.shape[0], boxes2.shape[0]), dtype=torch.float32, device=boxes1.device)
    return box_iou(boxes1, boxes2).to(device=boxes1.device, dtype=torch.float32)


def detection_match_stats(
    detections: Sequence[Mapping[str, torch.Tensor]],
    targets: Sequence[Mapping[str, torch.Tensor]],
    score_thresh: float,
    iou_thresholds: Sequence[float] = (0.1, 0.3, 0.5),
) -> dict[str, float]:
    totals: dict[str, float] = {"images": float(len(targets)), "gt_count": 0.0, "pred_count": 0.0}
    for threshold in iou_thresholds:
        totals[f"gt_matched_{threshold:g}"] = 0.0
        totals[f"pred_matched_{threshold:g}"] = 0.0

    for det, target in zip(detections, targets, strict=True):
        gt_boxes = target["boxes"].detach()
        pred_boxes = det.get("boxes", torch.empty((0, 6), device=gt_boxes.device)).detach()
        pred_scores = _prediction_scores(det, gt_boxes.device).detach()
        if pred_boxes.numel() == 0:
            pred_boxes = pred_boxes.reshape(0, 6).to(device=gt_boxes.device, dtype=torch.float32)
        else:
            pred_boxes = pred_boxes.reshape(-1, 6).to(device=gt_boxes.device, dtype=torch.float32)
            pred_boxes = pred_boxes[pred_scores >= score_thresh]

        totals["gt_count"] += float(gt_boxes.shape[0])
        totals["pred_count"] += float(pred_boxes.shape[0])
        iou = _box_iou_tensor(pred_boxes, gt_boxes)
        for threshold in iou_thresholds:
            key = f"{threshold:g}"
            if gt_boxes.shape[0] > 0 and pred_boxes.shape[0] > 0:
                totals[f"gt_matched_{key}"] += float((iou.max(dim=0).values >= threshold).sum().detach().cpu())
                totals[f"pred_matched_{key}"] += float((iou.max(dim=1).values >= threshold).sum().detach().cpu())

    metrics = {
        "images": totals["images"],
        "gt_count": totals["gt_count"],
        "pred_count": totals["pred_count"],
        "pred_per_image": totals["pred_count"] / max(totals["images"], 1.0),
        "gt_per_image": totals["gt_count"] / max(totals["images"], 1.0),
    }
    eps = 1e-6
    for threshold in iou_thresholds:
        key = f"{threshold:g}"
        recall = (totals[f"gt_matched_{key}"] + eps) / (totals["gt_count"] + eps)
        precision = (totals[f"pred_matched_{key}"] + eps) / (totals["pred_count"] + eps)
        metrics[f"recall_iou_{key}"] = recall
        metrics[f"precision_iou_{key}"] = precision
        metrics[f"f1_iou_{key}"] = (2.0 * precision * recall + eps) / (precision + recall + eps)
        metrics[f"matched_gt_iou_{key}"] = totals[f"gt_matched_{key}"]
        metrics[f"matched_pred_iou_{key}"] = totals[f"pred_matched_{key}"]
    return metrics


def sum_loss_dict(losses: Mapping[str, torch.Tensor]) -> torch.Tensor:
    values = list(losses.values())
    if not values:
        raise ValueError("RetinaNet returned an empty loss dictionary.")
    device = values[0].device
    return sum(value.to(device=device) for value in values)


def should_skip_step(local_bad: int | bool, device: torch.device) -> bool:
    local_bad = torch.tensor(
        [1 if local_bad else 0],
        dtype=torch.int32,
        device=device,
    )
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(local_bad, op=dist.ReduceOp.MAX)
    return bool(local_bad.item())


def is_nan_inf_exception(exc: Exception) -> bool:
    message = str(exc).lower()
    return ("nan" in message or "inf" in message) and ("logit" in message or "loss" in message)


def empty_detections(batch_size: int, device: torch.device) -> list[dict[str, torch.Tensor]]:
    return [
        {
            "boxes": torch.empty((0, 6), dtype=torch.float32, device=device),
            "labels": torch.empty((0,), dtype=torch.long, device=device),
            "labels_scores": torch.empty((0,), dtype=torch.float32, device=device),
        }
        for _ in range(int(batch_size))
    ]


def run_retinanet_train_epoch(model, loader, optimizer, scaler, device, amp: bool) -> dict[str, float]:
    model.train(True)
    total_loss = 0.0
    loss_parts: dict[str, float] = {}
    steps = 0
    nonfinite_steps = 0
    for batch in loader:
        batch = move_to_device(batch, device)
        image = batch["image"]
        targets = make_retinanet_targets(batch["targets"]["box"], device)
        optimizer.zero_grad(set_to_none=True)
        loss_dict = None
        loss = None
        forward_bad = False
        try:
            with autocast_context(device, amp):
                loss_dict = model(image, targets)
                loss = sum_loss_dict(loss_dict)
            forward_bad = not torch.isfinite(loss).detach().item()
        except ValueError as exc:
            if not is_nan_inf_exception(exc):
                raise
            forward_bad = True
        if should_skip_step(forward_bad, device):
            nonfinite_steps += 1
            optimizer.zero_grad(set_to_none=True)
            continue
        if loss is None or loss_dict is None:
            raise RuntimeError("RetinaNet loss was not computed after a finite forward pass.")
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

        total_loss += float(loss.detach().cpu())
        for key, value in loss_dict.items():
            loss_parts[key] = loss_parts.get(key, 0.0) + float(value.detach().cpu())
        steps += 1

    metrics = {"loss": total_loss / max(steps, 1), "steps": steps, "nonfinite_steps": nonfinite_steps}
    metrics.update({f"loss_{key}": value / max(steps, 1) for key, value in loss_parts.items()})
    return metrics


def run_retinanet_val_epoch(model, loader, device, amp: bool, args: argparse.Namespace) -> dict[str, float]:
    model.eval()
    roi_intersection = 0.0
    roi_denominator = 0.0
    roi_target = 0.0
    roi_pred = 0.0
    roi_confusion: dict[str, float] = {}
    box_totals: dict[str, float] = {}
    steps = 0
    nonfinite_forward_steps = 0

    with torch.no_grad():
        for batch in loader:
            batch = move_to_device(batch, device)
            image = batch["image"]
            target_roi = batch["targets"]["box"]["roi_prior"]
            targets = make_retinanet_targets(batch["targets"]["box"], device)
            try:
                with autocast_context(device, amp):
                    detections = model(image)
            except ValueError as exc:
                if not is_nan_inf_exception(exc):
                    raise
                detections = empty_detections(image.shape[0], device)
                nonfinite_forward_steps += 1
            pred_roi = detections_to_roi_prior(
                detections,
                spatial_shape=image.shape[2:],
                device=device,
                score_thresh=args.eval_score_thresh,
                mode=args.roi_prior_mode,
                sigma_scale=args.roi_prior_sigma_scale,
            )
            stats = soft_dice_stats_from_prob(pred_roi.detach(), target_roi)
            hard_stats = binary_confusion_from_prob(pred_roi.detach(), target_roi, threshold=0.5, target_threshold=0.5)
            match_stats = detection_match_stats(detections, targets, score_thresh=args.eval_score_thresh)

            roi_intersection += stats["intersection"]
            roi_denominator += stats["denominator"]
            roi_target += stats["target_sum"]
            roi_pred += stats["pred_sum"]
            merge_confusion(roi_confusion, hard_stats)
            for key, value in match_stats.items():
                box_totals[key] = box_totals.get(key, 0.0) + float(value)
            steps += 1

    roi_metrics = metrics_from_confusion(roi_confusion)
    metrics = {
        "roi_soft_dice": (2.0 * roi_intersection + 1e-6) / (roi_denominator + 1e-6),
        "roi_target_sum": roi_target,
        "roi_pred_sum": roi_pred,
        "steps": steps,
        "nonfinite_forward_steps": nonfinite_forward_steps,
    }
    metrics.update({f"hard_roi_{key}": value for key, value in roi_metrics.items()})

    images = max(box_totals.get("images", 0.0), 1.0)
    gt_count = box_totals.get("gt_count", 0.0)
    pred_count = box_totals.get("pred_count", 0.0)
    metrics["box_gt_count"] = gt_count
    metrics["box_pred_count"] = pred_count
    metrics["box_gt_per_image"] = gt_count / images
    metrics["box_pred_per_image"] = pred_count / images
    eps = 1e-6
    for threshold in (0.1, 0.3, 0.5):
        key = f"{threshold:g}"
        matched_gt = box_totals.get(f"matched_gt_iou_{key}", 0.0)
        matched_pred = box_totals.get(f"matched_pred_iou_{key}", 0.0)
        recall = (matched_gt + eps) / (gt_count + eps)
        precision = (matched_pred + eps) / (pred_count + eps)
        metrics[f"box_recall_iou_{key}"] = recall
        metrics[f"box_precision_iou_{key}"] = precision
        metrics[f"box_f1_iou_{key}"] = (2.0 * precision * recall + eps) / (precision + recall + eps)
        metrics[f"box_matched_gt_iou_{key}"] = matched_gt
        metrics[f"box_matched_pred_iou_{key}"] = matched_pred
    return metrics


def run_dense_epoch(model, loader, optimizer, loss_fn, scaler, device, amp: bool, train: bool) -> dict[str, float]:
    model.train(train)
    total_loss = 0.0
    total_intersection = 0.0
    total_denominator = 0.0
    total_target = 0.0
    total_pred = 0.0
    hard_confusion: dict[str, float] = {}
    steps = 0

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for batch in loader:
            batch = move_to_device(batch, device)
            image = batch["image"]
            target = batch["targets"]["box"]["roi_prior"]
            if train:
                optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, amp):
                outputs = model(image)
                loss = loss_fn(outputs, target)
            if train:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
                    optimizer.step()

            stats = soft_dice_stats_from_prob(outputs["roi_prior"].detach(), target)
            hard_stats = binary_confusion_from_prob(outputs["roi_prior"].detach(), target, threshold=0.5, target_threshold=0.5)
            total_loss += float(loss.detach().cpu())
            total_intersection += stats["intersection"]
            total_denominator += stats["denominator"]
            total_target += stats["target_sum"]
            total_pred += stats["pred_sum"]
            merge_confusion(hard_confusion, hard_stats)
            steps += 1

    hard_metrics = metrics_from_confusion(hard_confusion)
    metrics = {
        "loss": total_loss / max(steps, 1),
        "soft_dice": (2.0 * total_intersection + 1e-6) / (total_denominator + 1e-6),
        "target_sum": total_target,
        "pred_sum": total_pred,
        "steps": steps,
    }
    metrics.update({f"hard_roi_{key}": value for key, value in hard_metrics.items()})
    return metrics


def main() -> None:
    args = parse_args()
    distributed, device, rank, _, world_size = init_distributed()
    set_seed(args.seed, rank)
    configure_torch()

    if is_main_process():
        args.output_dir.mkdir(parents=True, exist_ok=True)
        write_json(args.output_dir / "config.json", vars(args))

    train_loader, train_sampler, train_size = make_cached_dataloader(
        args.train_cache,
        target_groups=("box",),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        distributed=distributed,
        shuffle=True,
        drop_last=True,
    )
    val_loader, _, val_size = make_cached_dataloader(
        args.val_cache,
        target_groups=("box",),
        batch_size=1,
        num_workers=max(0, args.num_workers // 2),
        distributed=False,
        shuffle=False,
        drop_last=False,
    )

    if args.mode == "retinanet":
        model = build_retinanet_detector(args).to(device)
        loss_fn = None
    else:
        model = DenseROIPriorBoxExpert3D(base_channels=args.base_channels).to(device)
        loss_fn = DenseROIPriorLoss(
            bce_weight=args.bce_weight,
            dice_weight=args.dice_weight,
            fullres_aux_weight=args.fullres_aux_weight,
        )
    model = maybe_compile(model, args.compile)
    if distributed:
        find_unused = args.mode == "retinanet"
        if device.type == "cuda":
            model = DDP(model, device_ids=[device.index], output_device=device.index, find_unused_parameters=find_unused)
        else:
            model = DDP(model, find_unused_parameters=find_unused)
    optimizer = build_optimizer(model, args.optimizer, args.lr, args.weight_decay, args.momentum)
    scheduler = build_poly_scheduler(optimizer, args.epochs)
    scaler = GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    start_epoch = 1
    best_score = float("-inf")
    if args.resume is not None:
        start_epoch, best_score = load_checkpoint(args.resume, model, optimizer, scheduler, scaler, map_location=device)

    if is_main_process():
        print(f"device={device} world_size={world_size}")
        print(f"mode={args.mode}")
        print(f"train_size={train_size} val_size={val_size}")
        print(f"params={count_parameters(unwrap_model(model))}")
        print(f"output_dir={args.output_dir}")

    for epoch in range(start_epoch, args.epochs + 1):
        timer = EpochTimer()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        if args.mode == "retinanet":
            train_metrics = run_retinanet_train_epoch(model, train_loader, optimizer, scaler, device, args.amp)
        else:
            train_metrics = run_dense_epoch(model, train_loader, optimizer, loss_fn, scaler, device, args.amp, train=True)
        scheduler.step()

        val_metrics = None
        score = best_score
        if epoch % args.val_every == 0 and is_main_process():
            val_model = model.module if hasattr(model, "module") else model
            if args.mode == "retinanet":
                val_metrics = run_retinanet_val_epoch(val_model, val_loader, device, args.amp, args)
                score = val_metrics["box_f1_iou_0.3"]
            else:
                val_metrics = run_dense_epoch(val_model, val_loader, optimizer, loss_fn, None, device, args.amp, train=False)
                score = val_metrics["soft_dice"]

        if is_main_process():
            improved = val_metrics is not None and score > best_score
            if improved:
                best_score = score
            record = {
                "epoch": epoch,
                "lr": current_lr(optimizer),
                "elapsed": timer.elapsed(),
                "train": train_metrics,
                "val": val_metrics,
            }
            append_jsonl(args.output_dir / "metrics.jsonl", record)
            print(record, flush=True)
            save_checkpoint(args.output_dir / "checkpoint_last.pt", model, optimizer, scheduler, scaler, epoch, best_score, args)
            if improved:
                save_checkpoint(args.output_dir / "checkpoint_best.pt", model, optimizer, scheduler, scaler, epoch, best_score, args)
            if args.save_every > 0 and epoch % args.save_every == 0:
                save_checkpoint(args.output_dir / f"checkpoint_epoch_{epoch:04d}.pt", model, optimizer, scheduler, scaler, epoch, best_score, args)
        barrier()

    cleanup_distributed()


if __name__ == "__main__":
    main()
