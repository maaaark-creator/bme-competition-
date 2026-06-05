from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.amp import GradScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from MoE.edge_focus.edge_focus_expert import (
    EdgeFocusLoss,
    PlanBasedBoundaryAttentionUNet3D,
    PlanBasedMultiScaleBoundaryAttentionUNet3D,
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
    parser = argparse.ArgumentParser(description="Train the boundary-attention edge expert.")
    parser.add_argument("--train-cache", type=Path, default=Path("MoE/cache/patch_train"))
    parser.add_argument("--val-cache", type=Path, default=Path("MoE/cache/patch_val"))
    parser.add_argument("--plans-json", type=Path, default=Path("data/nnUNetPlans.json"))
    parser.add_argument("--configuration", type=str, default="3d_fullres")
    parser.add_argument("--output-dir", type=Path, default=Path("MoE/edge_focus/runs/edge_focus_300ep"))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--weight-decay", type=float, default=3e-5)
    parser.add_argument("--optimizer", choices=("sgd", "adamw"), default="sgd")
    parser.add_argument("--momentum", type=float, default=0.99)
    parser.add_argument("--dice-weight", type=float, default=1.0)
    parser.add_argument("--seg-bce-weight", type=float, default=1.0)
    parser.add_argument("--edge-bce-weight", type=float, default=0.5)
    parser.add_argument("--attention-scale", type=float, default=1.0)
    parser.add_argument("--multiscale-edge", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--val-every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def build_model(args: argparse.Namespace):
    cls = PlanBasedMultiScaleBoundaryAttentionUNet3D if args.multiscale_edge else PlanBasedBoundaryAttentionUNet3D
    return cls(
        args.plans_json,
        configuration=args.configuration,
        attention_scale=args.attention_scale,
    )


def run_epoch(model, loader, optimizer, loss_fn, scaler, device, amp: bool, train: bool) -> dict[str, float]:
    model.train(train)
    total_loss = 0.0
    seg_confusion: dict[str, float] = {}
    edge_confusion: dict[str, float] = {}
    total_edge_bce = 0.0
    steps = 0

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for batch in loader:
            batch = move_to_device(batch, device)
            image = batch["image"]
            targets = batch["targets"]["edge_focus"]
            seg_target = targets["seg"]
            if train:
                optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, amp):
                outputs = model(image)
                loss = loss_fn(outputs, targets)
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

            seg_stats = binary_confusion_from_logits(outputs["seg_logits"].detach(), seg_target)
            edge_target = targets["edge"].to(outputs["edge_logits"].device, dtype=outputs["edge_logits"].dtype)
            edge_stats = binary_confusion_from_logits(outputs["edge_logits"].detach(), edge_target)
            edge_bce = torch.nn.functional.binary_cross_entropy_with_logits(outputs["edge_logits"].detach(), edge_target)
            total_loss += float(loss.detach().cpu())
            merge_confusion(seg_confusion, seg_stats)
            merge_confusion(edge_confusion, edge_stats)
            total_edge_bce += float(edge_bce.cpu())
            steps += 1

    seg_metrics = metrics_from_confusion(seg_confusion)
    edge_metrics = metrics_from_confusion(edge_confusion)
    metrics = {
        "loss": total_loss / max(steps, 1),
        "edge_bce": total_edge_bce / max(steps, 1),
        "steps": steps,
    }
    metrics.update(seg_metrics)
    metrics.update({f"edge_{key}": value for key, value in edge_metrics.items()})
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
        target_groups=("edge",),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        distributed=distributed,
        shuffle=True,
        drop_last=True,
    )
    val_loader, _, val_size = make_cached_dataloader(
        args.val_cache,
        target_groups=("edge",),
        batch_size=1,
        num_workers=max(0, args.num_workers // 2),
        distributed=False,
        shuffle=False,
        drop_last=False,
    )

    model = build_model(args).to(device)
    model = maybe_compile(model, args.compile)
    model = maybe_wrap_ddp(model, distributed, device)
    loss_fn = EdgeFocusLoss(
        dice_weight=args.dice_weight,
        seg_bce_weight=args.seg_bce_weight,
        edge_bce_weight=args.edge_bce_weight,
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

    for epoch in range(start_epoch, args.epochs + 1):
        timer = EpochTimer()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        train_metrics = run_epoch(model, train_loader, optimizer, loss_fn, scaler, device, args.amp, train=True)
        scheduler.step()

        val_metrics = None
        score = best_score
        if epoch % args.val_every == 0 and is_main_process():
            val_model = model.module if hasattr(model, "module") else model
            val_metrics = run_epoch(val_model, val_loader, optimizer, loss_fn, None, device, args.amp, train=False)
            score = val_metrics["dice"]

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

