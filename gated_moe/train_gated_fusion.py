from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
import sys
from typing import Mapping

import torch
from torch import Tensor, nn
from torch.amp import GradScaler
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from MoE.box.train_box_roi import (
    _parse_anchor_shapes,
    _parse_float_tuple,
    build_retinanet_detector,
    detections_to_roi_prior,
    empty_detections,
    is_nan_inf_exception,
)
from MoE.edge_focus.edge_correction_expert import PlanBasedBoundaryCorrectionUNet3D
from MoE.gated_moe.gated_fusion import EXPERT_ORDER, GatedMoEFusion, adapt_expert_outputs_to_logits
from MoE.normal_seg.normal_seg_expert import PlanBasedNormalSegUNet
from MoE.soft_edge.heatmap_soft_boundary_expert import MultiScaleImplicitSoftBoundaryExpert3D, make_normalized_coord_grid
from MoE.train_common import (
    EpochTimer,
    append_jsonl,
    autocast_context,
    barrier,
    binary_confusion_from_logits,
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
    maybe_wrap_ddp,
    merge_confusion,
    metrics_from_confusion,
    move_to_device,
    save_checkpoint,
    set_seed,
    unwrap_model,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train frozen-expert gated MoE fusion.")
    parser.add_argument("--train-cache", type=Path, default=Path("MoE/cache/patch_train"))
    parser.add_argument("--val-cache", type=Path, default=Path("MoE/cache/patch_val"))
    parser.add_argument("--plans-json", type=Path, default=Path("data/nnUNetPlans.json"))
    parser.add_argument("--configuration", type=str, default="3d_fullres")
    parser.add_argument("--output-dir", type=Path, default=Path("MoE/gated_moe/runs/frozen_experts_oracle_gate_60ep"))

    parser.add_argument("--normal-ckpt", type=Path, required=True)
    parser.add_argument("--soft-ckpt", type=Path, required=True)
    parser.add_argument("--edge-ckpt", type=Path, required=True)
    parser.add_argument("--box-ckpt", type=Path, required=True)

    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--optimizer", choices=("sgd", "adamw"), default="adamw")
    parser.add_argument("--momentum", type=float, default=0.99)
    parser.add_argument("--gate-hidden-channels", type=int, default=32)
    parser.add_argument("--gate-type", choices=("simple", "multiscale"), default="multiscale")
    parser.add_argument("--expert-dropout", type=float, default=0.05)
    parser.add_argument("--calibrate-expert-logits", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-extra-gate-inputs", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fusion-dice-weight", type=float, default=1.0)
    parser.add_argument("--fusion-bce-weight", type=float, default=0.8)
    parser.add_argument("--foreground-bce-weight", type=float, default=2.0)
    parser.add_argument("--boundary-bce-weight", type=float, default=2.0)
    parser.add_argument("--oracle-gate-weight", type=float, default=0.25)
    parser.add_argument("--oracle-foreground-weight", type=float, default=2.0)
    parser.add_argument("--oracle-boundary-weight", type=float, default=2.0)
    parser.add_argument("--gate-entropy-weight", type=float, default=0.003)
    parser.add_argument("--calibration-l2-weight", type=float, default=1e-4)
    parser.add_argument("--refine", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-confidence-inputs", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--val-every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--soft-query-chunk-size", type=int, default=65536)
    parser.add_argument("--soft-query-stride", type=int, default=2)
    parser.add_argument("--soft-local-channels", type=int, default=24)
    parser.add_argument("--soft-context-channels", type=int, default=32)
    parser.add_argument("--soft-hidden-channels", type=int, default=128)
    parser.add_argument("--soft-num-frequencies", type=int, default=6)
    parser.add_argument("--soft-mlp-layers", type=int, default=3)
    parser.add_argument("--soft-dropout", type=float, default=0.05)

    parser.add_argument("--box-backbone", choices=("resnet18", "resnet34", "resnet50"), default="resnet18")
    parser.add_argument("--box-anchor-shapes", type=_parse_anchor_shapes, default=_parse_anchor_shapes("4,4,4;8,8,8;16,16,16;32,32,32"))
    parser.add_argument("--box-feature-map-scales", type=_parse_float_tuple, default=(1.0, 2.0, 4.0, 8.0))
    parser.add_argument("--box-matcher", choices=("atss", "regular"), default="atss")
    parser.add_argument("--box-atss-num-candidates", type=int, default=4)
    parser.add_argument("--box-score-thresh", type=float, default=0.05)
    parser.add_argument("--box-eval-score-thresh", type=float, default=0.10)
    parser.add_argument("--box-nms-thresh", type=float, default=0.2)
    parser.add_argument("--box-detections-per-img", type=int, default=20)
    parser.add_argument("--box-roi-prior-mode", choices=("box", "gaussian"), default="gaussian")
    parser.add_argument("--box-roi-prior-sigma-scale", type=float, default=0.25)
    parser.add_argument("--box-amp", action=argparse.BooleanOptionalAction, default=False)
    return parser.parse_args()


def freeze_model(model: nn.Module) -> nn.Module:
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def load_frozen_checkpoint(name: str, model: nn.Module, checkpoint: Path, device: torch.device) -> nn.Module:
    if not checkpoint.exists():
        raise FileNotFoundError(f"{name} checkpoint not found: {checkpoint}")
    load_checkpoint(checkpoint, model, optimizer=None, scheduler=None, scaler=None, map_location=device)
    return freeze_model(model)


def match_spatial(x: Tensor, spatial_shape: tuple[int, int, int]) -> Tensor:
    if x.shape[2:] == spatial_shape:
        return x
    return F.interpolate(x, size=spatial_shape, mode="trilinear", align_corners=False)


def make_box_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        anchor_shapes=args.box_anchor_shapes,
        backbone=args.box_backbone,
        feature_map_scales=args.box_feature_map_scales,
        matcher=args.box_matcher,
        atss_num_candidates=args.box_atss_num_candidates,
        atss_center_in_gt=False,
        fg_iou_thresh=0.3,
        bg_iou_thresh=0.1,
        score_thresh=args.box_score_thresh,
        topk_candidates_per_level=1000,
        nms_thresh=args.box_nms_thresh,
        detections_per_img=args.box_detections_per_img,
    )


def build_frozen_experts(args: argparse.Namespace, device: torch.device) -> dict[str, nn.Module]:
    normal = PlanBasedNormalSegUNet(args.plans_json, configuration=args.configuration).to(device)
    soft = MultiScaleImplicitSoftBoundaryExpert3D(
        local_channels=args.soft_local_channels,
        context_channels=args.soft_context_channels,
        hidden_channels=args.soft_hidden_channels,
        num_frequencies=args.soft_num_frequencies,
        mlp_layers=args.soft_mlp_layers,
        dropout=args.soft_dropout,
    ).to(device)
    edge = PlanBasedBoundaryCorrectionUNet3D(args.plans_json, configuration=args.configuration).to(device)
    box = build_retinanet_detector(make_box_args(args)).to(device)

    experts = {
        "seg": load_frozen_checkpoint("normal", normal, args.normal_ckpt, device),
        "soft": load_frozen_checkpoint("soft", soft, args.soft_ckpt, device),
        "edge": load_frozen_checkpoint("edge", edge, args.edge_ckpt, device),
        "box": load_frozen_checkpoint("box", box, args.box_ckpt, device),
    }
    return experts


@torch.no_grad()
def query_implicit_dense_strided(model: MultiScaleImplicitSoftBoundaryExpert3D, image: Tensor, args: argparse.Namespace) -> dict[str, Tensor]:
    spatial_shape = tuple(int(v) for v in image.shape[2:])
    stride = max(int(args.soft_query_stride), 1)
    if stride <= 1:
        return model.query_dense(image, chunk_size=args.soft_query_chunk_size)

    low_shape = tuple(max(1, (dim + stride - 1) // stride) for dim in spatial_shape)
    coords = make_normalized_coord_grid(low_shape, device=image.device, dtype=image.dtype)
    outputs: dict[str, list[Tensor]] = {
        "occupancy_logits": [],
        "signed_distance": [],
        "soft_boundary_logits": [],
    }
    for start in range(0, coords.shape[0], args.soft_query_chunk_size):
        chunk_outputs = model(image, coords[start : start + args.soft_query_chunk_size])
        for key in outputs:
            outputs[key].append(chunk_outputs[key])

    dense: dict[str, Tensor] = {}
    for key, values in outputs.items():
        merged = torch.cat(values, dim=1)
        low_dense = merged.transpose(1, 2).reshape(image.shape[0], 1, *low_shape)
        dense[key] = F.interpolate(low_dense, size=spatial_shape, mode="trilinear", align_corners=False)
    return dense


def make_extra_gate_inputs(expert_outputs: Mapping[str, Mapping[str, Tensor] | Tensor], spatial_shape: tuple[int, int, int]) -> Tensor:
    box_raw = expert_outputs["box"]
    box_prior = box_raw if isinstance(box_raw, Tensor) else box_raw["roi_prior"]
    soft_raw = expert_outputs["soft"]
    edge_raw = expert_outputs["edge"]
    if isinstance(soft_raw, Tensor):
        soft_boundary = torch.sigmoid(soft_raw)
        soft_occupancy = torch.sigmoid(soft_raw)
    else:
        soft_boundary = torch.sigmoid(soft_raw["soft_boundary_logits"])
        soft_occupancy = torch.sigmoid(soft_raw.get("occupancy_logits", soft_raw["soft_boundary_logits"]))
    if isinstance(edge_raw, Tensor):
        edge_prob = torch.sigmoid(edge_raw)
    else:
        edge_prob = torch.sigmoid(edge_raw.get("edge_logits", edge_raw["seg_logits"]))
    return torch.cat(
        [
            match_spatial(box_prior.float(), spatial_shape),
            match_spatial(soft_boundary.float(), spatial_shape),
            match_spatial(soft_occupancy.float(), spatial_shape),
            match_spatial(edge_prob.float(), spatial_shape),
        ],
        dim=1,
    )


@torch.no_grad()
def run_frozen_experts(
    experts: Mapping[str, nn.Module],
    image: Tensor,
    device: torch.device,
    args: argparse.Namespace,
) -> tuple[dict[str, Tensor], Tensor | None]:
    expert_outputs: dict[str, Mapping[str, Tensor] | Tensor] = {}
    with autocast_context(device, args.amp):
        expert_outputs["seg"] = experts["seg"](image)
        expert_outputs["edge"] = experts["edge"](image)
        expert_outputs["soft"] = query_implicit_dense_strided(experts["soft"], image, args)

    try:
        with autocast_context(device, args.box_amp):
            detections = experts["box"](image)
    except ValueError as exc:
        if not is_nan_inf_exception(exc):
            raise
        detections = empty_detections(image.shape[0], device)

    roi_prior = detections_to_roi_prior(
        detections,
        spatial_shape=image.shape[2:],
        device=device,
        score_thresh=args.box_eval_score_thresh,
        mode=args.box_roi_prior_mode,
        sigma_scale=args.box_roi_prior_sigma_scale,
    )
    expert_outputs["box"] = {"roi_prior": roi_prior}
    extra_gate_inputs = make_extra_gate_inputs(expert_outputs, image.shape[2:]) if args.use_extra_gate_inputs else None
    expert_logits = adapt_expert_outputs_to_logits(expert_outputs, spatial_shape=image.shape[2:])
    return expert_logits, extra_gate_inputs


def target_boundary_weight(target: Tensor, foreground_weight: float, boundary_weight: float) -> Tensor:
    target = target.float()
    max_target = F.max_pool3d(target, kernel_size=3, stride=1, padding=1)
    min_target = -F.max_pool3d(-target, kernel_size=3, stride=1, padding=1)
    boundary = (max_target - min_target).clamp(0.0, 1.0)
    return 1.0 + foreground_weight * target + boundary_weight * boundary


def soft_dice_loss_with_logits(logits: Tensor, target: Tensor, eps: float = 1e-6) -> Tensor:
    target = target.to(device=logits.device, dtype=logits.dtype)
    prob = torch.sigmoid(logits)
    reduce_dims = tuple(range(2, logits.ndim))
    intersection = (prob * target).sum(dim=reduce_dims)
    denominator = prob.sum(dim=reduce_dims) + target.sum(dim=reduce_dims)
    dice = (2.0 * intersection + eps) / (denominator + eps)
    return 1.0 - dice.mean()


def oracle_gate_loss(outputs: Mapping[str, Tensor], target: Tensor, args: argparse.Namespace) -> Tensor:
    expert_stack = outputs.get("raw_expert_stack", outputs["expert_stack"]).detach()
    target = target.to(device=expert_stack.device, dtype=expert_stack.dtype)
    expert_prob = torch.sigmoid(expert_stack)
    oracle = torch.argmin(torch.abs(expert_prob - target), dim=1)
    gate_weights = outputs["gate_weights"].clamp_min(1e-6)
    oracle_log_prob = torch.log(gate_weights).gather(1, oracle.unsqueeze(1)).squeeze(1)
    weight = target_boundary_weight(
        target,
        foreground_weight=args.oracle_foreground_weight,
        boundary_weight=args.oracle_boundary_weight,
    ).squeeze(1)
    return -(oracle_log_prob * weight).sum() / weight.sum().clamp_min(1.0)


def gate_entropy_loss(outputs: Mapping[str, Tensor]) -> Tensor:
    gate_weights = outputs["gate_weights"].clamp_min(1e-6)
    entropy = -(gate_weights * torch.log(gate_weights)).sum(dim=1)
    return entropy.mean()


def fusion_training_loss(outputs: Mapping[str, Tensor], target: Tensor, args: argparse.Namespace) -> Tensor:
    logits = outputs["final_logit"]
    target = target.to(device=logits.device, dtype=logits.dtype)
    bce_weight = target_boundary_weight(
        target,
        foreground_weight=args.foreground_bce_weight,
        boundary_weight=args.boundary_bce_weight,
    ).to(dtype=logits.dtype)
    dice = soft_dice_loss_with_logits(logits, target)
    bce = F.binary_cross_entropy_with_logits(logits, target, weight=bce_weight)
    loss = args.fusion_dice_weight * dice + args.fusion_bce_weight * bce
    if args.oracle_gate_weight > 0:
        loss = loss + args.oracle_gate_weight * oracle_gate_loss(outputs, target, args)
    if args.gate_entropy_weight > 0:
        loss = loss + args.gate_entropy_weight * gate_entropy_loss(outputs)
    if args.calibration_l2_weight > 0 and "raw_expert_stack" in outputs:
        calibration_delta = outputs["expert_stack"] - outputs["raw_expert_stack"]
        loss = loss + args.calibration_l2_weight * calibration_delta.square().mean()
    return loss


def gate_weight_summary(outputs: Mapping[str, Tensor]) -> dict[str, float]:
    weights = outputs["gate_weights"].detach().float().mean(dim=(0, 2, 3, 4)).cpu()
    return {f"gate_mean_{name}": float(weights[idx]) for idx, name in enumerate(EXPERT_ORDER)}


def expert_metric_summary(expert_logits: Mapping[str, Tensor], target: Tensor) -> dict[str, float]:
    summary: dict[str, float] = {}
    for name in EXPERT_ORDER:
        metrics = metrics_from_confusion(binary_confusion_from_logits(expert_logits[name].detach(), target))
        summary[f"{name}_dice"] = metrics["dice"]
        summary[f"{name}_precision"] = metrics["precision"]
        summary[f"{name}_recall"] = metrics["recall"]
    return summary


def run_epoch(
    fusion_model: nn.Module,
    experts: Mapping[str, nn.Module],
    loader,
    optimizer,
    scaler,
    device: torch.device,
    args: argparse.Namespace,
    train: bool,
) -> dict[str, float]:
    fusion_model.train(train)
    total_loss = 0.0
    confusion: dict[str, float] = {}
    gate_sums = {f"gate_mean_{name}": 0.0 for name in EXPERT_ORDER}
    expert_sums = {f"{name}_{metric}": 0.0 for name in EXPERT_ORDER for metric in ("dice", "precision", "recall")}
    steps = 0

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for batch in loader:
            batch = move_to_device(batch, device)
            image = batch["image"]
            target = batch["targets"]["normal_seg"]["seg"]
            if train:
                optimizer.zero_grad(set_to_none=True)

            expert_logits, extra_gate_inputs = run_frozen_experts(experts, image, device, args)
            with autocast_context(device, args.amp):
                outputs = fusion_model(image, expert_logits, extra_gate_inputs=extra_gate_inputs)
                loss = fusion_training_loss(outputs, target, args)
            if train:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(fusion_model.parameters(), 5.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(fusion_model.parameters(), 5.0)
                    optimizer.step()

            merge_confusion(confusion, binary_confusion_from_logits(outputs["final_logit"].detach(), target))
            for key, value in gate_weight_summary(outputs).items():
                gate_sums[key] += value
            for key, value in expert_metric_summary(expert_logits, target).items():
                expert_sums[key] += value
            total_loss += float(loss.detach().cpu())
            steps += 1

    metrics = metrics_from_confusion(confusion)
    metrics["loss"] = total_loss / max(steps, 1)
    metrics["steps"] = steps
    metrics.update({key: value / max(steps, 1) for key, value in gate_sums.items()})
    metrics.update({key: value / max(steps, 1) for key, value in expert_sums.items()})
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
        target_groups=("normal",),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        distributed=distributed,
        shuffle=True,
        drop_last=True,
    )
    val_loader, _, val_size = make_cached_dataloader(
        args.val_cache,
        target_groups=("normal",),
        batch_size=1,
        num_workers=max(0, args.num_workers // 2),
        distributed=False,
        shuffle=False,
        drop_last=False,
    )

    experts = build_frozen_experts(args, device)
    fusion_model = GatedMoEFusion(
        image_channels=1,
        extra_gate_channels=4 if args.use_extra_gate_inputs else 0,
        hidden_channels=args.gate_hidden_channels,
        refine=args.refine,
        gate_type=args.gate_type,
        use_confidence_inputs=args.use_confidence_inputs,
        expert_dropout=args.expert_dropout,
        calibrate_expert_logits=args.calibrate_expert_logits,
    ).to(device)
    fusion_model = maybe_compile(fusion_model, args.compile)
    fusion_model = maybe_wrap_ddp(fusion_model, distributed, device)
    optimizer = build_optimizer(fusion_model, args.optimizer, args.lr, args.weight_decay, args.momentum)
    scheduler = build_poly_scheduler(optimizer, args.epochs)
    scaler = GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    start_epoch = 1
    best_score = float("-inf")
    if args.resume is not None:
        start_epoch, best_score = load_checkpoint(args.resume, fusion_model, optimizer, scheduler, scaler, map_location=device)

    if is_main_process():
        frozen_params = {name: count_parameters(model) for name, model in experts.items()}
        print(f"device={device} world_size={world_size}")
        print(f"train_size={train_size} val_size={val_size}")
        print(f"fusion_params={count_parameters(unwrap_model(fusion_model))}")
        print(f"frozen_expert_params={frozen_params}")
        print(f"output_dir={args.output_dir}")
        print("training_mode=frozen_experts_only_gate_and_refine_trainable")

    for epoch in range(start_epoch, args.epochs + 1):
        timer = EpochTimer()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        train_metrics = run_epoch(fusion_model, experts, train_loader, optimizer, scaler, device, args, train=True)
        scheduler.step()

        val_metrics = None
        score = best_score
        if epoch % args.val_every == 0 and is_main_process():
            val_model = fusion_model.module if hasattr(fusion_model, "module") else fusion_model
            val_metrics = run_epoch(val_model, experts, val_loader, optimizer, None, device, args, train=False)
            score = val_metrics["dice"]

        if is_main_process():
            improved = val_metrics is not None and score > best_score
            if improved:
                best_score = score
            record = {
                "epoch": epoch,
                "lr": current_lr(optimizer),
                "elapsed": timer.elapsed(),
                "score": score,
                "best_score": best_score,
                "train": train_metrics,
                "val": val_metrics,
            }
            append_jsonl(args.output_dir / "metrics.jsonl", record)
            print(record, flush=True)
            save_checkpoint(args.output_dir / "checkpoint_last.pt", fusion_model, optimizer, scheduler, scaler, epoch, best_score, args)
            if improved:
                save_checkpoint(args.output_dir / "checkpoint_best.pt", fusion_model, optimizer, scheduler, scaler, epoch, best_score, args)
            if args.save_every > 0 and epoch % args.save_every == 0:
                save_checkpoint(args.output_dir / f"checkpoint_epoch_{epoch:04d}.pt", fusion_model, optimizer, scheduler, scaler, epoch, best_score, args)
        barrier()

    cleanup_distributed()


if __name__ == "__main__":
    main()

