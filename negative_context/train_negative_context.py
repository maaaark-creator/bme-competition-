from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import Tensor
from torch.amp import GradScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from MoE.negative_context.negative_context_expert import (
    NegativeContextLoss,
    PlanBasedNegativeContextUNet3D,
    make_negative_context_targets,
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
    parser = argparse.ArgumentParser(description="Train the hard-negative context / FP suppression expert.")
    parser.add_argument("--train-cache", type=Path, default=Path("MoE/cache/patch_train"))
    parser.add_argument("--val-cache", type=Path, default=Path("MoE/cache/patch_val"))
    parser.add_argument("--plans-json", type=Path, default=Path("data/nnUNetPlans.json"))
    parser.add_argument("--configuration", type=str, default="3d_fullres")
    parser.add_argument("--output-dir", type=Path, default=Path("MoE/negative_context/runs/negative_context_180ep"))
    parser.add_argument("--init-normal-ckpt", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--optimizer", choices=("sgd", "adamw"), default="sgd")
    parser.add_argument("--momentum", type=float, default=0.99)
    parser.add_argument("--presence-hidden", type=int, default=32)
    parser.add_argument("--presence-dropout", type=float, default=0.10)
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
    parser.add_argument("--save-every", type=int, default=25)
    parser.add_argument("--val-every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def build_model(args: argparse.Namespace) -> PlanBasedNegativeContextUNet3D:
    return PlanBasedNegativeContextUNet3D(
        args.plans_json,
        configuration=args.configuration,
        presence_hidden=args.presence_hidden,
        presence_dropout=args.presence_dropout,
    )


def load_matching_weights(init_ckpt: Path, model: torch.nn.Module, device: torch.device) -> dict[str, int]:
    try:
        checkpoint = torch.load(init_ckpt, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(init_ckpt, map_location=device)
    source = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    target = model.state_dict()
    matched = {}
    skipped_shape = 0
    skipped_missing = 0
    for key, value in source.items():
        if key not in target:
            skipped_missing += 1
            continue
        if tuple(value.shape) != tuple(target[key].shape):
            skipped_shape += 1
            continue
        matched[key] = value
    target.update(matched)
    model.load_state_dict(target, strict=True)
    return {
        "matched": len(matched),
        "skipped_shape": skipped_shape,
        "skipped_missing": skipped_missing,
        "source_total": len(source),
        "target_total": len(target),
    }


def presence_confusion_from_logits(logits: Tensor, target: Tensor, threshold: float = 0.5) -> dict[str, float]:
    presence_target = (target.float().flatten(1).sum(dim=1) > 0).float()
    presence_prob = torch.sigmoid(logits.detach().float()).view(-1)
    pred = (presence_prob >= threshold).float()
    tp = (pred * presence_target).sum()
    fp = (pred * (1.0 - presence_target)).sum()
    fn = ((1.0 - pred) * presence_target).sum()
    tn = ((1.0 - pred) * (1.0 - presence_target)).sum()
    return {
        "tp": float(tp.cpu()),
        "fp": float(fp.cpu()),
        "fn": float(fn.cpu()),
        "tn": float(tn.cpu()),
        "target_voxels": float(presence_target.sum().cpu()),
        "pred_voxels": float(pred.sum().cpu()),
        "total_voxels": float(presence_target.numel()),
    }


def add_masked_prob_sums(sums: dict[str, float], outputs: dict[str, Tensor], target: Tensor, neg_targets: dict[str, Tensor]) -> None:
    lesion_prob = torch.sigmoid(outputs["lesion_logits"].detach().float())
    suppress_prob = torch.sigmoid(outputs["suppress_logits"].detach().float())
    lesion_mask = target.detach().float() > 0.5
    negative_mask = neg_targets["negative_weight"].detach().float() > 0.0
    empty_mask = neg_targets["presence_target"].view(-1, 1, 1, 1, 1) < 0.5

    def add_mean(prefix: str, prob: Tensor, mask: Tensor) -> None:
        mask_f = mask.to(device=prob.device, dtype=prob.dtype)
        sums[prefix + "_sum"] = sums.get(prefix + "_sum", 0.0) + float((prob * mask_f).sum().cpu())
        sums[prefix + "_count"] = sums.get(prefix + "_count", 0.0) + float(mask_f.sum().cpu())

    add_mean("fg_lesion_prob", lesion_prob, lesion_mask)
    add_mean("bg_lesion_prob", lesion_prob, negative_mask)
    add_mean("fg_suppress_prob", suppress_prob, lesion_mask)
    add_mean("bg_suppress_prob", suppress_prob, negative_mask)
    add_mean("empty_lesion_prob", lesion_prob, empty_mask.expand_as(lesion_prob))


def finalize_masked_prob_sums(metrics: dict[str, float], sums: dict[str, float]) -> None:
    for key, value in list(sums.items()):
        if not key.endswith("_sum"):
            continue
        prefix = key[: -len("_sum")]
        count = sums.get(prefix + "_count", 0.0)
        metrics[prefix + "_mean"] = float(value / max(count, 1.0))


def run_epoch(model, loader, optimizer, loss_fn, scaler, device, args: argparse.Namespace, train: bool) -> dict[str, float]:
    model.train(train)
    total_loss = 0.0
    component_sums: dict[str, float] = {}
    lesion_confusion: dict[str, float] = {}
    suppress_confusion: dict[str, float] = {}
    presence_confusion: dict[str, float] = {}
    prob_sums: dict[str, float] = {}
    steps = 0

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for batch in loader:
            batch = move_to_device(batch, device)
            image = batch["image"]
            target = batch["targets"]["normal_seg"]["seg"]

            if train:
                optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, args.amp):
                outputs = model(image)
                loss, loss_parts = loss_fn(outputs, target, image, return_components=True)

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

            neg_targets = make_negative_context_targets(
                image.detach().float(),
                target.detach().float(),
                tissue_epsilon=args.tissue_epsilon,
                dilation_kernel=args.dilation_kernel,
                near_lesion_weight=args.near_lesion_weight,
                empty_patch_weight=args.empty_patch_weight,
            )
            merge_confusion(lesion_confusion, binary_confusion_from_logits(outputs["lesion_logits"].detach(), target))
            merge_confusion(suppress_confusion, binary_confusion_from_logits(outputs["suppress_logits"].detach(), neg_targets["suppress_target"]))
            merge_confusion(presence_confusion, presence_confusion_from_logits(outputs["presence_logit"].detach(), target))
            add_masked_prob_sums(prob_sums, outputs, target, neg_targets)

            total_loss += float(loss.detach().cpu())
            for key, value in loss_parts.items():
                component_sums[key] = component_sums.get(key, 0.0) + float(value.detach().cpu())
            steps += 1

    metrics = metrics_from_confusion(lesion_confusion)
    suppress_metrics = metrics_from_confusion(suppress_confusion)
    presence_metrics = metrics_from_confusion(presence_confusion)
    metrics.update({
        "loss": total_loss / max(steps, 1),
        "steps": steps,
    })
    metrics.update({f"loss_{key}": value / max(steps, 1) for key, value in component_sums.items()})
    metrics.update({f"suppress_{key}": value for key, value in suppress_metrics.items()})
    metrics.update({f"presence_{key}": value for key, value in presence_metrics.items()})
    finalize_masked_prob_sums(metrics, prob_sums)
    return metrics


def validation_score(metrics: dict[str, float], args: argparse.Namespace) -> float:
    recall_gap = max(0.0, float(args.min_recall_for_score) - float(metrics.get("recall", 0.0)))
    return (
        float(metrics.get("dice", 0.0))
        + float(args.score_precision_weight) * float(metrics.get("precision", 0.0))
        + float(args.score_presence_weight) * float(metrics.get("presence_accuracy", 0.0))
        - float(args.score_recall_penalty) * recall_gap
    )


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

