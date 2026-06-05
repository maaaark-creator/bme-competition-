from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.amp import GradScaler
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from MoE.soft_edge.heatmap_soft_boundary_expert import (
    ImplicitSoftBoundaryLoss,
    MultiScaleImplicitSoftBoundaryExpert3D,
    make_normalized_coord_grid,
)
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
    parser = argparse.ArgumentParser(description="Train fusion-friendly implicit SDF expert v2.")
    parser.add_argument("--train-cache", type=Path, default=Path("MoE/cache/patch_train"))
    parser.add_argument("--val-cache", type=Path, default=Path("MoE/cache/patch_val"))
    parser.add_argument("--output-dir", type=Path, default=Path("MoE/soft_edge/runs/implicit_sdf_v2_dense_180ep"))
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=5e-5)
    parser.add_argument("--optimizer", choices=("sgd", "adamw"), default="adamw")
    parser.add_argument("--momentum", type=float, default=0.99)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False)

    parser.add_argument("--implicit-local-channels", type=int, default=32)
    parser.add_argument("--implicit-context-channels", type=int, default=48)
    parser.add_argument("--implicit-hidden-channels", type=int, default=160)
    parser.add_argument("--implicit-num-frequencies", type=int, default=6)
    parser.add_argument("--implicit-mlp-layers", type=int, default=4)
    parser.add_argument("--implicit-dropout", type=float, default=0.05)

    parser.add_argument("--point-occupancy-weight", type=float, default=0.35)
    parser.add_argument("--point-sdm-weight", type=float, default=1.0)
    parser.add_argument("--point-boundary-weight", type=float, default=0.25)
    parser.add_argument("--point-sdm-boundary-weight", type=float, default=2.0)
    parser.add_argument("--dense-stride", type=int, default=4)
    parser.add_argument("--dense-query-chunk-size", type=int, default=65536)
    parser.add_argument("--dense-loss-weight", type=float, default=0.20)
    parser.add_argument("--dense-boundary-loss-weight", type=float, default=0.05)
    parser.add_argument("--score-dense-dice-weight", type=float, default=1.0)
    parser.add_argument("--score-boundary-dice-weight", type=float, default=0.20)
    parser.add_argument("--score-mae-weight", type=float, default=0.20)

    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--val-every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def build_model(args: argparse.Namespace) -> MultiScaleImplicitSoftBoundaryExpert3D:
    return MultiScaleImplicitSoftBoundaryExpert3D(
        local_channels=args.implicit_local_channels,
        context_channels=args.implicit_context_channels,
        hidden_channels=args.implicit_hidden_channels,
        num_frequencies=args.implicit_num_frequencies,
        mlp_layers=args.implicit_mlp_layers,
        dropout=args.implicit_dropout,
    )


def soft_dice_loss_with_logits(logits: Tensor, target: Tensor, eps: float = 1e-6) -> Tensor:
    target = target.to(device=logits.device, dtype=logits.dtype)
    prob = torch.sigmoid(logits)
    reduce_dims = tuple(range(2, logits.ndim))
    intersection = (prob * target).sum(dim=reduce_dims)
    denominator = prob.sum(dim=reduce_dims) + target.sum(dim=reduce_dims)
    dice = (2.0 * intersection + eps) / (denominator + eps)
    return 1.0 - dice.mean()


def query_dense_strided(
    model: MultiScaleImplicitSoftBoundaryExpert3D,
    image: Tensor,
    stride: int,
    chunk_size: int,
) -> dict[str, Tensor]:
    spatial_shape = tuple(int(v) for v in image.shape[2:])
    stride = max(int(stride), 1)
    if stride <= 1:
        return model.query_dense(image, chunk_size=chunk_size)

    low_shape = tuple(max(1, (dim + stride - 1) // stride) for dim in spatial_shape)
    coords = make_normalized_coord_grid(low_shape, device=image.device, dtype=image.dtype)
    outputs: dict[str, list[Tensor]] = {
        "occupancy_logits": [],
        "signed_distance": [],
        "soft_boundary_logits": [],
    }
    for start in range(0, coords.shape[0], chunk_size):
        chunk_outputs = model(image, coords[start : start + chunk_size])
        for key in outputs:
            outputs[key].append(chunk_outputs[key])

    dense: dict[str, Tensor] = {}
    for key, values in outputs.items():
        merged = torch.cat(values, dim=1)
        dense[key] = merged.transpose(1, 2).reshape(image.shape[0], 1, *low_shape)
    return dense


def downsample_target(target: Tensor, spatial_shape: tuple[int, int, int]) -> Tensor:
    target = target.float()
    if target.shape[2:] == spatial_shape:
        return target
    return F.interpolate(target, size=spatial_shape, mode="trilinear", align_corners=False)


def dense_fusion_loss(dense_outputs: dict[str, Tensor], batch_targets: dict[str, dict[str, Tensor]], args: argparse.Namespace) -> Tensor:
    normal_target = downsample_target(batch_targets["normal_seg"]["seg"], dense_outputs["signed_distance"].shape[2:])
    soft_boundary_target = downsample_target(batch_targets["soft_edge"]["soft_boundary"], dense_outputs["soft_boundary_logits"].shape[2:])

    sdm_logits = dense_outputs["signed_distance"] * 8.0
    occupancy_loss = soft_dice_loss_with_logits(sdm_logits, normal_target)
    occupancy_bce = F.binary_cross_entropy_with_logits(sdm_logits, normal_target)
    boundary_loss = F.binary_cross_entropy_with_logits(dense_outputs["soft_boundary_logits"], soft_boundary_target)
    return args.dense_loss_weight * (occupancy_loss + 0.5 * occupancy_bce) + args.dense_boundary_loss_weight * boundary_loss


def dense_confusions(dense_outputs: dict[str, Tensor], batch_targets: dict[str, dict[str, Tensor]]) -> dict[str, dict[str, float]]:
    normal_target = downsample_target(batch_targets["normal_seg"]["seg"], dense_outputs["signed_distance"].shape[2:])
    soft_boundary_target = downsample_target(batch_targets["soft_edge"]["soft_boundary"], dense_outputs["soft_boundary_logits"].shape[2:])
    return {
        "sdm": binary_confusion_from_logits(dense_outputs["signed_distance"].detach() * 8.0, normal_target, target_threshold=0.5),
        "boundary": binary_confusion_from_logits(
            dense_outputs["soft_boundary_logits"].detach(),
            soft_boundary_target,
            threshold=0.5,
            target_threshold=0.5,
        ),
    }


def reduce_sum_dict(values_by_key: dict[str, float]) -> dict[str, float]:
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        return {key: float(value) for key, value in values_by_key.items()}
    keys = sorted(values_by_key.keys())
    reduce_device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    values = torch.tensor([float(values_by_key[key]) for key in keys], dtype=torch.float64, device=reduce_device)
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    return {key: float(value) for key, value in zip(keys, values.detach().cpu().tolist(), strict=True)}


def run_epoch(model, loader, optimizer, loss_fn, device, args: argparse.Namespace, train: bool, scaler=None) -> dict[str, float]:
    model.train(train)
    total_loss = 0.0
    total_point_loss = 0.0
    total_dense_loss = 0.0
    total_sdm_mae = 0.0
    total_boundary_sdm_mae = 0.0
    total_sign_accuracy = 0.0
    total_boundary_bce = 0.0
    point_sdm_confusion: dict[str, float] = {}
    point_boundary_confusion: dict[str, float] = {}
    dense_sdm_confusion: dict[str, float] = {}
    dense_boundary_confusion: dict[str, float] = {}
    steps = 0

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for batch in loader:
            batch = move_to_device(batch, device)
            image = batch["image"]
            point_targets = batch["targets"]["implicit_soft_edge"]
            if train:
                optimizer.zero_grad(set_to_none=True)

            with autocast_context(device, args.amp):
                outputs = model(image, point_targets["coords_zyx"])
                point_loss = loss_fn(outputs, point_targets)
                dense_outputs = query_dense_strided(model, image, args.dense_stride, args.dense_query_chunk_size)
                d_loss = dense_fusion_loss(dense_outputs, batch["targets"], args)
                loss = point_loss + d_loss

            if train:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 8.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 8.0)
                    optimizer.step()

            with torch.no_grad():
                sdm_target = point_targets["signed_distance"].to(outputs["signed_distance"].device, dtype=outputs["signed_distance"].dtype)
                boundary_target = point_targets["soft_boundary"].to(outputs["soft_boundary_logits"].device, dtype=outputs["soft_boundary_logits"].dtype)
                sdm_abs_error = torch.abs(outputs["signed_distance"].detach() - sdm_target)
                boundary_weight = boundary_target.detach().clamp_min(0.0)
                total_sdm_mae += float(torch.mean(sdm_abs_error).cpu())
                total_boundary_sdm_mae += float((sdm_abs_error * boundary_weight).sum().div(boundary_weight.sum().clamp_min(1.0)).cpu())
                total_sign_accuracy += float(((outputs["signed_distance"].detach() >= 0.0) == (sdm_target >= 0.0)).float().mean().cpu())
                total_boundary_bce += float(
                    F.binary_cross_entropy_with_logits(outputs["soft_boundary_logits"].detach(), boundary_target).cpu()
                )
                merge_confusion(
                    point_sdm_confusion,
                    binary_confusion_from_logits(outputs["signed_distance"].detach() * 8.0, sdm_target, target_threshold=0.0),
                )
                merge_confusion(
                    point_boundary_confusion,
                    binary_confusion_from_logits(outputs["soft_boundary_logits"].detach(), boundary_target, target_threshold=0.5),
                )
                dense_stats = dense_confusions(dense_outputs, batch["targets"])
                merge_confusion(dense_sdm_confusion, dense_stats["sdm"])
                merge_confusion(dense_boundary_confusion, dense_stats["boundary"])
                total_loss += float(loss.detach().cpu())
                total_point_loss += float(point_loss.detach().cpu())
                total_dense_loss += float(d_loss.detach().cpu())
                steps += 1

    point_sdm_metrics = metrics_from_confusion(reduce_sum_dict(point_sdm_confusion))
    point_boundary_metrics = metrics_from_confusion(reduce_sum_dict(point_boundary_confusion))
    dense_sdm_metrics = metrics_from_confusion(reduce_sum_dict(dense_sdm_confusion))
    dense_boundary_metrics = metrics_from_confusion(reduce_sum_dict(dense_boundary_confusion))
    summed = reduce_sum_dict(
        {
            "loss": total_loss,
            "point_loss": total_point_loss,
            "dense_loss": total_dense_loss,
            "sdm_mae": total_sdm_mae,
            "boundary_sdm_mae": total_boundary_sdm_mae,
            "sign_accuracy": total_sign_accuracy,
            "boundary_bce": total_boundary_bce,
            "steps": float(steps),
        }
    )
    steps_for_average = max(summed.get("steps", 1.0), 1.0)
    metrics = {
        "loss": summed["loss"] / steps_for_average,
        "point_loss": summed["point_loss"] / steps_for_average,
        "dense_loss": summed["dense_loss"] / steps_for_average,
        "sdm_mae": summed["sdm_mae"] / steps_for_average,
        "boundary_sdm_mae": summed["boundary_sdm_mae"] / steps_for_average,
        "sign_accuracy": summed["sign_accuracy"] / steps_for_average,
        "boundary_bce": summed["boundary_bce"] / steps_for_average,
        "steps": summed["steps"],
    }
    metrics.update({f"point_sdm_mask_{key}": value for key, value in point_sdm_metrics.items()})
    metrics.update({f"point_boundary_{key}": value for key, value in point_boundary_metrics.items()})
    metrics.update({f"dense_sdm_mask_{key}": value for key, value in dense_sdm_metrics.items()})
    metrics.update({f"dense_boundary_{key}": value for key, value in dense_boundary_metrics.items()})
    return metrics


def validation_score(metrics: dict[str, float], args: argparse.Namespace) -> float:
    return (
        args.score_dense_dice_weight * metrics.get("dense_sdm_mask_dice", 0.0)
        + args.score_boundary_dice_weight * metrics.get("dense_boundary_dice", 0.0)
        - args.score_mae_weight * metrics.get("boundary_sdm_mae", 0.0)
    )


def main() -> None:
    args = parse_args()
    distributed, device, rank, _, world_size = init_distributed()
    set_seed(args.seed, rank)
    configure_torch()

    if is_main_process():
        args.output_dir.mkdir(parents=True, exist_ok=True)
        write_json(args.output_dir / "config.json", vars(args))

    target_groups = ("normal", "soft", "implicit")
    train_loader, train_sampler, train_size = make_cached_dataloader(
        args.train_cache,
        target_groups=target_groups,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        distributed=distributed,
        shuffle=True,
        drop_last=True,
    )
    val_loader, val_sampler, val_size = make_cached_dataloader(
        args.val_cache,
        target_groups=target_groups,
        batch_size=1,
        num_workers=max(1, args.num_workers // 2),
        distributed=distributed,
        shuffle=False,
        drop_last=False,
    )

    model = build_model(args).to(device)
    model = maybe_compile(model, args.compile)
    model = maybe_wrap_ddp(model, distributed, device)
    loss_fn = ImplicitSoftBoundaryLoss(
        occupancy_weight=args.point_occupancy_weight,
        sdm_weight=args.point_sdm_weight,
        boundary_weight=args.point_boundary_weight,
        sdm_boundary_weight=args.point_sdm_boundary_weight,
    )
    optimizer = build_optimizer(model, args.optimizer, args.lr, args.weight_decay, args.momentum)
    scheduler = build_poly_scheduler(optimizer, args.epochs)
    scaler = GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    start_epoch = 1
    best_score = float("-inf")
    if args.resume is not None:
        start_epoch, best_score = load_checkpoint(args.resume, model, optimizer, scheduler, scaler, map_location=device)

    if is_main_process():
        print(f"device={device} world_size={world_size}")
        print(f"train_size={train_size} val_size={val_size}")
        print(f"params={count_parameters(unwrap_model(model))}")
        print(f"output_dir={args.output_dir}")
        print("training_mode=implicit_sdf_v2_dense_fusion_friendly")
        print("best_score=dense_sdm_mask_dice + boundary_weight*dense_boundary_dice - mae_weight*boundary_sdm_mae")

    for epoch in range(start_epoch, args.epochs + 1):
        timer = EpochTimer()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        if val_sampler is not None:
            val_sampler.set_epoch(0)

        train_metrics = run_epoch(model, train_loader, optimizer, loss_fn, device, args, train=True, scaler=scaler)
        scheduler.step()

        val_metrics = None
        score = best_score
        if epoch % args.val_every == 0:
            val_model = model.module if hasattr(model, "module") else model
            val_metrics = run_epoch(val_model, val_loader, optimizer, loss_fn, device, args, train=False, scaler=None)
            score = validation_score(val_metrics, args)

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
            save_checkpoint(args.output_dir / "checkpoint_last.pt", model, optimizer, scheduler, scaler, epoch, best_score, args)
            if improved:
                save_checkpoint(args.output_dir / "checkpoint_best.pt", model, optimizer, scheduler, scaler, epoch, best_score, args)
            if args.save_every > 0 and epoch % args.save_every == 0:
                save_checkpoint(args.output_dir / f"checkpoint_epoch_{epoch:04d}.pt", model, optimizer, scheduler, scaler, epoch, best_score, args)
        barrier()

    cleanup_distributed()


if __name__ == "__main__":
    main()
