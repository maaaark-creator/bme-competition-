from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.amp import GradScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from MoE.soft_edge.heatmap_soft_boundary_expert import (
    HeatmapSoftBoundaryLoss,
    ImplicitSoftBoundaryLoss,
    MultiScaleImplicitSoftBoundaryExpert3D,
    PlanBasedSoftBoundaryUNet3D,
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
    parser = argparse.ArgumentParser(description="Train the soft-edge / neural distance-field expert.")
    parser.add_argument("--train-cache", type=Path, default=Path("MoE/cache/patch_train"))
    parser.add_argument("--val-cache", type=Path, default=Path("MoE/cache/patch_val"))
    parser.add_argument("--plans-json", type=Path, default=Path("data/nnUNetPlans.json"))
    parser.add_argument("--configuration", type=str, default="3d_fullres")
    parser.add_argument("--output-dir", type=Path, default=Path("MoE/soft_edge/runs/implicit_sdf_300ep"))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--weight-decay", type=float, default=3e-5)
    parser.add_argument("--optimizer", choices=("sgd", "adamw"), default="sgd")
    parser.add_argument("--momentum", type=float, default=0.99)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--refine", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--implicit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--implicit-local-channels", type=int, default=24)
    parser.add_argument("--implicit-context-channels", type=int, default=32)
    parser.add_argument("--implicit-hidden-channels", type=int, default=128)
    parser.add_argument("--implicit-num-frequencies", type=int, default=6)
    parser.add_argument("--implicit-mlp-layers", type=int, default=3)
    parser.add_argument("--implicit-dropout", type=float, default=0.05)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--val-every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def build_model(args: argparse.Namespace):
    if args.implicit:
        return MultiScaleImplicitSoftBoundaryExpert3D(
            local_channels=args.implicit_local_channels,
            context_channels=args.implicit_context_channels,
            hidden_channels=args.implicit_hidden_channels,
            num_frequencies=args.implicit_num_frequencies,
            mlp_layers=args.implicit_mlp_layers,
            dropout=args.implicit_dropout,
        )
    return PlanBasedSoftBoundaryUNet3D(
        args.plans_json,
        configuration=args.configuration,
        refine=args.refine,
    )


def run_epoch(model, loader, optimizer, loss_fn, device, amp: bool, train: bool, implicit: bool, scaler=None) -> dict[str, float]:
    model.train(train)
    total_loss = 0.0
    total_sdm_mae = 0.0
    total_boundary_sdm_mae = 0.0
    total_sign_accuracy = 0.0
    total_boundary_bce = 0.0
    sdm_confusion: dict[str, float] = {}
    boundary_confusion: dict[str, float] = {}
    steps = 0

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for batch in loader:
            batch = move_to_device(batch, device)
            image = batch["image"]
            if train:
                optimizer.zero_grad(set_to_none=True)

            with autocast_context(device, amp):
                if implicit:
                    targets = batch["targets"]["implicit_soft_edge"]
                    outputs = model(image, targets["coords_zyx"])
                    loss = loss_fn(outputs, targets)
                    sdm_target = targets["signed_distance"].to(outputs["signed_distance"].device, dtype=outputs["signed_distance"].dtype)
                    boundary_target = targets["soft_boundary"].to(outputs["soft_boundary_logits"].device, dtype=outputs["soft_boundary_logits"].dtype)
                else:
                    targets = batch["targets"]["soft_edge"]
                    outputs = model(image)
                    loss = loss_fn(outputs, targets)
                    sdm_target = targets["signed_distance"].to(outputs["signed_distance"].device, dtype=outputs["signed_distance"].dtype)
                    boundary_target = targets["soft_boundary"].to(outputs["soft_boundary_logits"].device, dtype=outputs["soft_boundary_logits"].dtype)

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

            with torch.no_grad():
                pred_sdm = outputs["signed_distance"].detach()
                sdm_abs_error = torch.abs(pred_sdm - sdm_target)
                boundary_weight = boundary_target.detach().clamp_min(0.0)
                total_sdm_mae += float(torch.mean(sdm_abs_error).cpu())
                total_boundary_sdm_mae += float((sdm_abs_error * boundary_weight).sum().div(boundary_weight.sum().clamp_min(1.0)).cpu())
                total_sign_accuracy += float(((pred_sdm >= 0.0) == (sdm_target >= 0.0)).float().mean().cpu())
                total_boundary_bce += float(
                    torch.nn.functional.binary_cross_entropy_with_logits(
                        outputs["soft_boundary_logits"].detach(),
                        boundary_target,
                    ).cpu()
                )
                merge_confusion(sdm_confusion, binary_confusion_from_logits(pred_sdm * 8.0, sdm_target, threshold=0.5, target_threshold=0.0))
                merge_confusion(
                    boundary_confusion,
                    binary_confusion_from_logits(outputs["soft_boundary_logits"].detach(), boundary_target, threshold=0.5, target_threshold=0.5),
                )
                total_loss += float(loss.detach().cpu())
                steps += 1

    sdm_mask_metrics = metrics_from_confusion(sdm_confusion)
    boundary_metrics = metrics_from_confusion(boundary_confusion)
    metrics = {
        "loss": total_loss / max(steps, 1),
        "sdm_mae": total_sdm_mae / max(steps, 1),
        "boundary_sdm_mae": total_boundary_sdm_mae / max(steps, 1),
        "sign_accuracy": total_sign_accuracy / max(steps, 1),
        "boundary_bce": total_boundary_bce / max(steps, 1),
        "steps": steps,
    }
    metrics.update({f"sdm_mask_{key}": value for key, value in sdm_mask_metrics.items()})
    metrics.update({f"boundary_{key}": value for key, value in boundary_metrics.items()})
    return metrics


def main() -> None:
    args = parse_args()
    distributed, device, rank, _, world_size = init_distributed()
    set_seed(args.seed, rank)
    configure_torch()

    target_groups = ("implicit",) if args.implicit else ("soft",)
    if is_main_process():
        args.output_dir.mkdir(parents=True, exist_ok=True)
        write_json(args.output_dir / "config.json", vars(args))

    train_loader, train_sampler, train_size = make_cached_dataloader(
        args.train_cache,
        target_groups=target_groups,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        distributed=distributed,
        shuffle=True,
        drop_last=True,
    )
    val_loader, _, val_size = make_cached_dataloader(
        args.val_cache,
        target_groups=target_groups,
        batch_size=1,
        num_workers=max(0, args.num_workers // 2),
        distributed=False,
        shuffle=False,
        drop_last=False,
    )

    model = build_model(args).to(device)
    model = maybe_compile(model, args.compile)
    model = maybe_wrap_ddp(model, distributed, device)
    loss_fn = ImplicitSoftBoundaryLoss() if args.implicit else HeatmapSoftBoundaryLoss()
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
        print(f"implicit={args.implicit} output_dir={args.output_dir}")

    for epoch in range(start_epoch, args.epochs + 1):
        timer = EpochTimer()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        train_metrics = run_epoch(model, train_loader, optimizer, loss_fn, device, args.amp, True, args.implicit, scaler)
        scheduler.step()

        val_metrics = None
        score = best_score
        if epoch % args.val_every == 0 and is_main_process():
            val_model = model.module if hasattr(model, "module") else model
            val_metrics = run_epoch(val_model, val_loader, optimizer, loss_fn, device, args.amp, False, args.implicit)
            score = -val_metrics["boundary_sdm_mae"]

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

