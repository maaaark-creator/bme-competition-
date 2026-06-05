from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
import sys
from typing import Mapping

import torch
from torch import Tensor, nn
from torch.amp import GradScaler
import torch.distributed as dist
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
from MoE.gated_moe.gated_fusion_v3 import DualBaseGatedFusion3D, RESIDUAL_GATE_NAMES, match_spatial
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
    parser = argparse.ArgumentParser(description="Train dual-base residual gated MoE fusion.")
    parser.add_argument("--train-cache", type=Path, default=Path("MoE/cache/patch_train"))
    parser.add_argument("--val-cache", type=Path, default=Path("MoE/cache/patch_val"))
    parser.add_argument("--plans-json", type=Path, default=Path("data/nnUNetPlans.json"))
    parser.add_argument("--configuration", type=str, default="3d_fullres")
    parser.add_argument("--output-dir", type=Path, default=Path("MoE/gated_moe/runs/dualbase_residual_gate_20ep"))

    parser.add_argument("--normal-ckpt", type=Path, required=True)
    parser.add_argument("--soft-ckpt", type=Path, required=True)
    parser.add_argument("--edge-ckpt", type=Path, required=True)
    parser.add_argument("--box-ckpt", type=Path, required=True)

    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--optimizer", choices=("sgd", "adamw"), default="adamw")
    parser.add_argument("--momentum", type=float, default=0.99)
    parser.add_argument("--gate-hidden-channels", type=int, default=32)
    parser.add_argument("--correction-dropout", type=float, default=0.02)
    parser.add_argument("--soft-sdf-scale", type=float, default=4.0)
    parser.add_argument("--soft-occupancy-weight", type=float, default=0.30)
    parser.add_argument("--soft-adapter-delta-scale", type=float, default=1.0)
    parser.add_argument("--box-logit-scale", type=float, default=0.25)
    parser.add_argument("--refine-delta-scale", type=float, default=1.5)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--val-every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--fusion-dice-weight", type=float, default=1.0)
    parser.add_argument("--fusion-bce-weight", type=float, default=0.8)
    parser.add_argument("--foreground-bce-weight", type=float, default=2.0)
    parser.add_argument("--boundary-bce-weight", type=float, default=2.5)
    parser.add_argument("--improvement-weight", type=float, default=0.12)
    parser.add_argument("--residual-l1-weight", type=float, default=0.004)
    parser.add_argument("--gate-l1-weight", type=float, default=0.004)
    parser.add_argument("--box-outside-penalty-weight", type=float, default=0.015)
    parser.add_argument("--base-consistency-weight", type=float, default=0.03)
    parser.add_argument("--soft-query-chunk-size", type=int, default=65536)
    parser.add_argument("--soft-query-stride", type=int, default=4)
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
    parser.add_argument("--box-score-thresh", type=float, default=0.03)
    parser.add_argument("--box-eval-score-thresh", type=float, default=0.05)
    parser.add_argument("--box-nms-thresh", type=float, default=0.3)
    parser.add_argument("--box-detections-per-img", type=int, default=50)
    parser.add_argument("--box-roi-prior-mode", choices=("box", "gaussian"), default="gaussian")
    parser.add_argument("--box-roi-prior-sigma-scale", type=float, default=0.35)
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
    experts = {
        "normal": PlanBasedNormalSegUNet(args.plans_json, configuration=args.configuration).to(device),
        "soft": MultiScaleImplicitSoftBoundaryExpert3D(
            local_channels=args.soft_local_channels,
            context_channels=args.soft_context_channels,
            hidden_channels=args.soft_hidden_channels,
            num_frequencies=args.soft_num_frequencies,
            mlp_layers=args.soft_mlp_layers,
            dropout=args.soft_dropout,
        ).to(device),
        "edge": PlanBasedBoundaryCorrectionUNet3D(args.plans_json, configuration=args.configuration).to(device),
        "box": build_retinanet_detector(make_box_args(args)).to(device),
    }
    experts["normal"] = load_frozen_checkpoint("normal", experts["normal"], args.normal_ckpt, device)
    experts["soft"] = load_frozen_checkpoint("soft", experts["soft"], args.soft_ckpt, device)
    experts["edge"] = load_frozen_checkpoint("edge", experts["edge"], args.edge_ckpt, device)
    experts["box"] = load_frozen_checkpoint("box", experts["box"], args.box_ckpt, device)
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


@torch.no_grad()
def run_frozen_experts(
    experts: Mapping[str, nn.Module],
    image: Tensor,
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, Tensor]:
    spatial_shape = tuple(int(v) for v in image.shape[2:])
    with autocast_context(device, args.amp):
        normal_outputs = experts["normal"](image)
        edge_outputs = experts["edge"](image)
        soft_outputs = query_implicit_dense_strided(experts["soft"], image, args)

    try:
        with autocast_context(device, args.box_amp):
            detections = experts["box"](image)
    except ValueError as exc:
        if not is_nan_inf_exception(exc):
            raise
        detections = empty_detections(image.shape[0], device)

    box_prior = detections_to_roi_prior(
        detections,
        spatial_shape=spatial_shape,
        device=device,
        score_thresh=args.box_eval_score_thresh,
        mode=args.box_roi_prior_mode,
        sigma_scale=args.box_roi_prior_sigma_scale,
    )
    return {
        "edge_logit": edge_outputs["seg_logits"],
        "normal_logit": normal_outputs["seg_logits"],
        "soft_sdf": soft_outputs["signed_distance"],
        "soft_boundary_logit": soft_outputs["soft_boundary_logits"],
        "soft_occupancy_logit": soft_outputs["occupancy_logits"],
        "edge_boundary_logit": edge_outputs.get("edge_logits", edge_outputs["seg_logits"]),
        "box_prior": box_prior,
    }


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


def weighted_binary_cross_entropy_from_prob(prob: Tensor, target: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    prob32 = prob.float().clamp(eps, 1.0 - eps)
    target32 = target.float()
    weight32 = weight.float()
    bce = -(target32 * torch.log(prob32) + (1.0 - target32) * torch.log1p(-prob32))
    return (bce * weight32).sum() / weight32.sum().clamp_min(1.0)


def fusion_training_loss(outputs: Mapping[str, Tensor], target: Tensor, args: argparse.Namespace) -> Tensor:
    logits = outputs["final_logit"]
    target = target.to(device=logits.device, dtype=logits.dtype)
    bce_weight = target_boundary_weight(target, args.foreground_bce_weight, args.boundary_bce_weight).to(dtype=logits.dtype)
    dice = soft_dice_loss_with_logits(logits, target)
    bce = F.binary_cross_entropy_with_logits(logits, target, weight=bce_weight)
    loss = args.fusion_dice_weight * dice + args.fusion_bce_weight * bce

    if args.improvement_weight > 0:
        final_err = torch.abs(torch.sigmoid(outputs["final_logit"]) - target)
        base_err = torch.abs(torch.sigmoid(outputs["base_logit"].detach()) - target)
        improvement_weight = target_boundary_weight(target, args.foreground_bce_weight, args.boundary_bce_weight).to(dtype=logits.dtype)
        improvement = (F.relu(final_err - base_err) * improvement_weight).sum() / improvement_weight.sum().clamp_min(1.0)
        loss = loss + args.improvement_weight * improvement
    if args.residual_l1_weight > 0:
        weight = (1.0 + target).to(dtype=logits.dtype)
        loss = loss + args.residual_l1_weight * (outputs["residual_logit"].abs() * weight).mean()
    if args.gate_l1_weight > 0:
        gates = outputs["residual_gates"]
        loss = loss + args.gate_l1_weight * gates.mean()
    if args.box_outside_penalty_weight > 0:
        box_gate = outputs["residual_gates"][:, 3:4]
        box_prob = torch.sigmoid(outputs["box_logit"].detach())
        outside_box = (1.0 - box_prob).clamp(0.0, 1.0)
        loss = loss + args.box_outside_penalty_weight * (box_gate * outside_box).mean()
    if args.base_consistency_weight > 0:
        base_alpha = outputs["base_alpha"]
        normal_prob = torch.sigmoid(outputs["normal_logit"].detach())
        edge_prob = torch.sigmoid(outputs["edge_logit"].detach())
        normal_err = torch.abs(normal_prob - target)
        edge_err = torch.abs(edge_prob - target)
        target_alpha = (normal_err < edge_err).to(dtype=base_alpha.dtype)
        consistency_weight = target_boundary_weight(target, args.foreground_bce_weight, args.boundary_bce_weight).to(dtype=base_alpha.dtype)
        consistency = weighted_binary_cross_entropy_from_prob(base_alpha, target_alpha, consistency_weight)
        loss = loss + args.base_consistency_weight * consistency
    return loss


def summarize_residual_gates(outputs: Mapping[str, Tensor]) -> dict[str, float]:
    means = outputs["residual_gates"].detach().float().mean(dim=(0, 2, 3, 4)).cpu()
    return {f"gate_mean_{name}": float(means[idx]) for idx, name in enumerate(RESIDUAL_GATE_NAMES)}


def summarize_expert_metrics(evidence: Mapping[str, Tensor], outputs: Mapping[str, Tensor], target: Tensor) -> dict[str, float]:
    tensors = {
        "base": outputs["base_logit"],
        "edge": outputs["edge_logit"],
        "normal": outputs["normal_logit"],
        "raw_edge": outputs["raw_edge_logit"],
        "raw_normal": outputs["raw_normal_logit"],
        "soft": outputs["soft_logit"],
        "box": outputs["box_logit"],
    }
    summary: dict[str, float] = {}
    for name, logits in tensors.items():
        metrics = metrics_from_confusion(binary_confusion_from_logits(logits.detach(), target))
        summary[f"{name}_dice"] = metrics["dice"]
        summary[f"{name}_precision"] = metrics["precision"]
        summary[f"{name}_recall"] = metrics["recall"]
    box_prior = evidence["box_prior"].detach()
    summary["box_prior_mean"] = float(box_prior.float().mean().cpu())
    summary["box_prior_max"] = float(box_prior.float().amax().cpu())
    summary["base_alpha_mean"] = float(outputs["base_alpha"].detach().float().mean().cpu())
    summary["base_alpha_min"] = float(outputs["base_alpha"].detach().float().amin().cpu())
    summary["base_alpha_max"] = float(outputs["base_alpha"].detach().float().amax().cpu())
    return summary


def reduce_sum_dict(values_by_key: Mapping[str, float]) -> dict[str, float]:
    if not (dist.is_available() and dist.is_initialized()):
        return {key: float(value) for key, value in values_by_key.items()}
    keys = sorted(values_by_key.keys())
    reduce_device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    values = torch.tensor([float(values_by_key[key]) for key in keys], dtype=torch.float64, device=reduce_device)
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    return {key: float(value) for key, value in zip(keys, values.detach().cpu().tolist(), strict=True)}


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
    gate_sums = {f"gate_mean_{name}": 0.0 for name in RESIDUAL_GATE_NAMES}
    expert_sums = {
        f"{name}_{metric}": 0.0
        for name in ("base", "edge", "normal", "raw_edge", "raw_normal", "soft", "box")
        for metric in ("dice", "precision", "recall")
    }
    expert_sums["box_prior_mean"] = 0.0
    expert_sums["box_prior_max"] = 0.0
    expert_sums["base_alpha_mean"] = 0.0
    expert_sums["base_alpha_min"] = 0.0
    expert_sums["base_alpha_max"] = 0.0
    steps = 0

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for batch in loader:
            batch = move_to_device(batch, device)
            image = batch["image"]
            target = batch["targets"]["normal_seg"]["seg"]
            if train:
                optimizer.zero_grad(set_to_none=True)

            evidence = run_frozen_experts(experts, image, device, args)
            with autocast_context(device, args.amp):
                outputs = fusion_model(image, evidence)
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
            for key, value in summarize_residual_gates(outputs).items():
                gate_sums[key] += value
            for key, value in summarize_expert_metrics(evidence, outputs, target).items():
                expert_sums[key] += value
            total_loss += float(loss.detach().cpu())
            steps += 1

    confusion = reduce_sum_dict(confusion)
    metrics = metrics_from_confusion(confusion)
    summed_aux = reduce_sum_dict(
        {
            "loss": total_loss,
            "steps": steps,
            **gate_sums,
            **expert_sums,
        }
    )
    for key, value in gate_sums.items():
        metrics[key] = summed_aux[key]
    for key, value in expert_sums.items():
        metrics[key] = summed_aux[key]
    metrics["loss"] = summed_aux["loss"]
    metrics["steps"] = summed_aux["steps"]
    steps_for_average = max(metrics.get("steps", 1.0), 1.0)
    metrics["loss"] = metrics["loss"] / steps_for_average
    for key in list(gate_sums.keys()) + list(expert_sums.keys()):
        metrics[key] = metrics[key] / steps_for_average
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
    val_loader, val_sampler, val_size = make_cached_dataloader(
        args.val_cache,
        target_groups=("normal",),
        batch_size=1,
        num_workers=max(1, args.num_workers // 2),
        distributed=distributed,
        shuffle=False,
        drop_last=False,
    )

    experts = build_frozen_experts(args, device)
    fusion_model = DualBaseGatedFusion3D(
        hidden_channels=args.gate_hidden_channels,
        soft_sdf_scale=args.soft_sdf_scale,
        soft_occupancy_weight=args.soft_occupancy_weight,
        soft_adapter_delta_scale=args.soft_adapter_delta_scale,
        box_logit_scale=args.box_logit_scale,
        refine_delta_scale=args.refine_delta_scale,
        correction_dropout=args.correction_dropout,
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
        print("training_mode=dual_base_residual_gate_frozen_experts")

    for epoch in range(start_epoch, args.epochs + 1):
        timer = EpochTimer()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        if val_sampler is not None:
            val_sampler.set_epoch(0)

        train_metrics = run_epoch(fusion_model, experts, train_loader, optimizer, scaler, device, args, train=True)
        scheduler.step()

        val_metrics = None
        score = best_score
        if epoch % args.val_every == 0:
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

