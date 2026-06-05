from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.amp import GradScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from MoE.negative_context.negative_context_expert import NegativeContextLoss
from MoE.negative_context.negative_context_transformer_expert import TransformerNegativeContextExpert3D
from MoE.negative_context.train_negative_context import load_matching_weights, run_epoch, validation_score
from MoE.train_common import (
    EpochTimer,
    append_jsonl,
    barrier,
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
    save_checkpoint,
    set_seed,
    unwrap_model,
    write_json,
)


def parse_token_grid(value: str) -> tuple[int, int, int]:
    parts = [int(part.strip()) for part in value.split(",") if part.strip()]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("token grid must be D,H,W, for example 8,16,16")
    if min(parts) < 1:
        raise argparse.ArgumentTypeError("token grid entries must be positive")
    return tuple(parts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train transformer-refined negative context expert.")
    parser.add_argument("--train-cache", type=Path, default=Path("MoE/cache/patch_train"))
    parser.add_argument("--val-cache", type=Path, default=Path("MoE/cache/patch_val"))
    parser.add_argument("--plans-json", type=Path, default=Path("data/nnUNetPlans.json"))
    parser.add_argument("--configuration", type=str, default="3d_fullres")
    parser.add_argument("--output-dir", type=Path, default=Path("MoE/negative_context/runs/negative_context_transformer_120ep"))
    parser.add_argument("--init-normal-ckpt", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--optimizer", choices=("sgd", "adamw"), default="sgd")
    parser.add_argument("--momentum", type=float, default=0.99)
    parser.add_argument("--presence-hidden", type=int, default=32)
    parser.add_argument("--presence-dropout", type=float, default=0.10)
    parser.add_argument("--transformer-hidden", type=int, default=32)
    parser.add_argument("--transformer-heads", type=int, default=4)
    parser.add_argument("--transformer-layers", type=int, default=2)
    parser.add_argument("--transformer-mlp-ratio", type=float, default=4.0)
    parser.add_argument("--transformer-dropout", type=float, default=0.10)
    parser.add_argument("--transformer-token-grid", type=parse_token_grid, default=(8, 16, 16))
    parser.add_argument("--transformer-residual-scale", type=float, default=1.0)
    parser.add_argument("--lesion-dice-weight", type=float, default=1.0)
    parser.add_argument("--lesion-bce-weight", type=float, default=0.6)
    parser.add_argument("--suppress-bce-weight", type=float, default=0.8)
    parser.add_argument("--presence-bce-weight", type=float, default=0.25)
    parser.add_argument("--fp-penalty-weight", type=float, default=0.45)
    parser.add_argument("--exclusion-weight", type=float, default=0.08)
    parser.add_argument("--lesion-pos-weight", type=float, default=2.0)
    parser.add_argument("--lesion-background-weight", type=float, default=1.0)
    parser.add_argument("--suppress-pos-weight", type=float, default=2.0)
    parser.add_argument("--suppress-lesion-neg-weight", type=float, default=4.0)
    parser.add_argument("--tissue-epsilon", type=float, default=1e-3)
    parser.add_argument("--dilation-kernel", type=int, default=9)
    parser.add_argument("--near-lesion-weight", type=float, default=4.0)
    parser.add_argument("--empty-patch-weight", type=float, default=2.0)
    parser.add_argument("--score-precision-weight", type=float, default=0.20)
    parser.add_argument("--score-presence-weight", type=float, default=0.05)
    parser.add_argument("--score-recall-penalty", type=float, default=0.25)
    parser.add_argument("--min-recall-for-score", type=float, default=0.25)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--save-every", type=int, default=20)
    parser.add_argument("--val-every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def build_model(args: argparse.Namespace) -> TransformerNegativeContextExpert3D:
    return TransformerNegativeContextExpert3D(
        args.plans_json,
        configuration=args.configuration,
        presence_hidden=args.presence_hidden,
        presence_dropout=args.presence_dropout,
        transformer_hidden=args.transformer_hidden,
        transformer_heads=args.transformer_heads,
        transformer_layers=args.transformer_layers,
        transformer_mlp_ratio=args.transformer_mlp_ratio,
        transformer_dropout=args.transformer_dropout,
        transformer_token_grid=args.transformer_token_grid,
        transformer_residual_scale=args.transformer_residual_scale,
    )


def main() -> None:
    args = parse_args()
    distributed, device, rank, _, world_size = init_distributed()
    set_seed(args.seed, rank)
    configure_torch()

    if is_main_process():
        args.output_dir.mkdir(parents=True, exist_ok=True)
        config = vars(args).copy()
        config["transformer_token_grid"] = list(args.transformer_token_grid)
        write_json(args.output_dir / "config.json", config)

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

    model = build_model(args).to(device)
    init_summary = None
    if args.init_normal_ckpt is not None:
        init_summary = load_matching_weights(args.init_normal_ckpt, model, device)
    model = maybe_compile(model, args.compile)
    model = maybe_wrap_ddp(model, distributed, device)

    loss_fn = NegativeContextLoss(
        lesion_dice_weight=args.lesion_dice_weight,
        lesion_bce_weight=args.lesion_bce_weight,
        suppress_bce_weight=args.suppress_bce_weight,
        presence_bce_weight=args.presence_bce_weight,
        fp_penalty_weight=args.fp_penalty_weight,
        exclusion_weight=args.exclusion_weight,
        lesion_pos_weight=args.lesion_pos_weight,
        lesion_background_weight=args.lesion_background_weight,
        suppress_pos_weight=args.suppress_pos_weight,
        suppress_lesion_neg_weight=args.suppress_lesion_neg_weight,
        tissue_epsilon=args.tissue_epsilon,
        dilation_kernel=args.dilation_kernel,
        near_lesion_weight=args.near_lesion_weight,
        empty_patch_weight=args.empty_patch_weight,
        deep_supervision=True,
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
        print(f"init_normal_ckpt={args.init_normal_ckpt}")
        print(f"transformer_token_grid={args.transformer_token_grid}")
        if init_summary is not None:
            print(f"init_summary={init_summary}")
        print(
            "best_score = dice"
            f" + {args.score_precision_weight}*precision"
            f" + {args.score_presence_weight}*presence_accuracy"
            f" - {args.score_recall_penalty}*max(0,{args.min_recall_for_score}-recall)"
        )

    for epoch in range(start_epoch, args.epochs + 1):
        timer = EpochTimer()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        train_metrics = run_epoch(model, train_loader, optimizer, loss_fn, scaler, device, args, train=True)
        scheduler.step()

        val_metrics = None
        score = best_score
        if epoch % args.val_every == 0 and is_main_process():
            val_model = model.module if hasattr(model, "module") else model
            val_metrics = run_epoch(val_model, val_loader, optimizer, loss_fn, None, device, args, train=False)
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

