from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.amp import GradScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from MoE.edge_focus.edge_correction_expert import (
    EdgeCorrectionLoss,
    PlanBasedBoundaryCorrectionUNet3D,
    soft_mask_boundary_prob,
)
from MoE.train_common import (
    EpochTimer,
    append_jsonl,
    autocast_context,
    barrier,
    binary_confusion_from_logits,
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
    parser = argparse.ArgumentParser(description="Train the boundary-correction edge expert.")
    parser.add_argument("--train-cache", type=Path, default=Path("MoE/cache/patch_train"))
    parser.add_argument("--val-cache", type=Path, default=Path("MoE/cache/patch_val"))
    parser.add_argument("--plans-json", type=Path, default=Path("data/nnUNetPlans.json"))
    parser.add_argument("--configuration", type=str, default="3d_fullres")
    parser.add_argument("--output-dir", type=Path, default=Path("MoE/edge_focus/runs/edge_correction_300ep"))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--optimizer", choices=("sgd", "adamw"), default="sgd")
    parser.add_argument("--momentum", type=float, default=0.99)
    parser.add_argument("--dice-weight", type=float, default=1.0)
    parser.add_argument("--seg-bce-weight", type=float, default=0.8)
    parser.add_argument("--edge-bce-weight", type=float, default=0.4)
    parser.add_argument("--edge-dice-weight", type=float, default=0.7)
    parser.add_argument("--coarse-weight", type=float, default=0.35)
    parser.add_argument("--boundary-consistency-weight", type=float, default=0.15)
    parser.add_argument("--correction-l1-weight", type=float, default=0.01)
    parser.add_argument("--edge-pos-weight", type=float, default=4.0)
    parser.add_argument("--attention-scale", type=float, default=1.5)
    parser.add_argument("--correction-convs", type=int, default=2)
    parser.add_argument("--delta-scale", type=float, default=2.0)
    parser.add_argument("--multiscale-edge", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--best-edge-weight", type=float, default=0.25)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--val-every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def build_model(args: argparse.Namespace):
    return PlanBasedBoundaryCorrectionUNet3D(
        args.plans_json,
        configuration=args.configuration,
        attention_scale=args.attention_scale,
        correction_convs=args.correction_convs,
        delta_scale=args.delta_scale,
        multiscale_edge=args.multiscale_edge,
    )


def run_epoch(model, loader, optimizer, loss_fn, scaler, device, amp: bool, train: bool) -> dict[str, float]:
    model.train(train)
    total_loss = 0.0
    total_edge_bce = 0.0
    total_delta_l1 = 0.0
    seg_confusion: dict[str, float] = {}
    edge_confusion: dict[str, float] = {}
    coarse_confusion: dict[str, float] = {}
    seg_boundary_confusion: dict[str, float] = {}
    steps = 0

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for batch in loader:
            batch = move_to_device(batch, device)
            image = batch["image"]
            targets = batch["targets"]["edge_focus"]
            seg_target = targets["seg"]
            edge_target = targets["edge"]
            if train:
                optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, amp):
                outputs = model(image)
                loss = loss_fn(outputs, targets)
            if train:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                    optimizer.step()

            seg_stats = binary_confusion_from_logits(outputs["seg_logits"].detach(), seg_target)
            edge_stats = binary_confusion_from_logits(outputs["edge_logits"].detach(), edge_target)
            coarse_stats = binary_confusion_from_logits(outputs["coarse_logits"].detach(), seg_target)
            seg_boundary_prob = soft_mask_boundary_prob(outputs["seg_prob"].detach().to(dtype=torch.float32))
            seg_boundary_stats = binary_confusion_from_prob(seg_boundary_prob, edge_target, threshold=0.20)

            edge_target_f = edge_target.to(outputs["edge_logits"].device, dtype=outputs["edge_logits"].dtype)
            edge_loss_weight = 1.0 + loss_fn.edge_pos_weight * edge_target_f
            edge_bce = torch.nn.functional.binary_cross_entropy_with_logits(
                outputs["edge_logits"].detach(),
                edge_target_f,
                weight=edge_loss_weight,
            )
            delta_l1 = outputs["delta_logits"].detach().abs().mean()

            total_loss += float(loss.detach().cpu())
            total_edge_bce += float(edge_bce.cpu())
            total_delta_l1 += float(delta_l1.cpu())
            merge_confusion(seg_confusion, seg_stats)
            merge_confusion(edge_confusion, edge_stats)
            merge_confusion(coarse_confusion, coarse_stats)
            merge_confusion(seg_boundary_confusion, seg_boundary_stats)
            steps += 1

    seg_metrics = metrics_from_confusion(seg_confusion)
    edge_metrics = metrics_from_confusion(edge_confusion)
    coarse_metrics = metrics_from_confusion(coarse_confusion)
    seg_boundary_metrics = metrics_from_confusion(seg_boundary_confusion)
    metrics = {
        "loss": total_loss / max(steps, 1),
        "edge_bce": total_edge_bce / max(steps, 1),
        "delta_l1": total_delta_l1 / max(steps, 1),
        "steps": steps,
    }
    metrics.update(seg_metrics)
    metrics.update({f"edge_{key}": value for key, value in edge_metrics.items()})
    metrics.update({f"coarse_{key}": value for key, value in coarse_metrics.items()})
    metrics.update({f"seg_boundary_{key}": value for key, value in seg_boundary_metrics.items()})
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
    loss_fn = EdgeCorrectionLoss(
        dice_weight=args.dice_weight,
        seg_bce_weight=args.seg_bce_weight,
        edge_bce_weight=args.edge_bce_weight,
        edge_dice_weight=args.edge_dice_weight,
        coarse_weight=args.coarse_weight,
        boundary_consistency_weight=args.boundary_consistency_weight,
        correction_l1_weight=args.correction_l1_weight,
        edge_pos_weight=args.edge_pos_weight,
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
        print(f"best_score = val dice + {args.best_edge_weight} * val edge_dice")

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
            score = val_metrics["dice"] + args.best_edge_weight * val_metrics["edge_dice"]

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

