from __future__ import annotations

import json
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from MoE.moe_mask_target_converter import CachedMoEPatchDataset, moe_collate


def init_distributed() -> tuple[bool, torch.device, int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1

    if torch.cuda.is_available():
        if distributed:
            torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank if distributed else 0)
    else:
        device = torch.device("cpu")

    if distributed and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
    return distributed, device, rank, local_rank, world_size


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def is_main_process() -> bool:
    return not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0


def barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def set_seed(seed: int, rank: int = 0) -> None:
    seed = int(seed) + int(rank)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def configure_torch() -> None:
    torch.backends.cudnn.benchmark = True
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")


def move_to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, Tensor):
        return value.to(device=device, non_blocking=True)
    if isinstance(value, Mapping):
        return {key: move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move_to_device(item, device) for item in value)
    return value


def autocast_context(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def make_cached_dataloader(
    cache_folder: str | Path,
    target_groups: Sequence[str],
    batch_size: int,
    num_workers: int,
    distributed: bool,
    shuffle: bool,
    drop_last: bool,
    split_name: str | None = None,
) -> tuple[DataLoader, DistributedSampler | None, int]:
    dataset = CachedMoEPatchDataset(
        cache_folder=cache_folder,
        split_name=split_name,
        target_groups=target_groups,
        load_image_from_cache=True,
        load_image_from_b2nd=False,
    )
    sampler = DistributedSampler(dataset, shuffle=shuffle, drop_last=drop_last) if distributed else None
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        collate_fn=moe_collate,
        drop_last=drop_last,
    )
    return loader, sampler, len(dataset)


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, DDP) else model


def maybe_compile(model: nn.Module, enabled: bool) -> nn.Module:
    if enabled and hasattr(torch, "compile"):
        return torch.compile(model)
    return model


def maybe_wrap_ddp(model: nn.Module, distributed: bool, device: torch.device) -> nn.Module:
    if not distributed:
        return model
    if device.type == "cuda":
        return DDP(model, device_ids=[device.index], output_device=device.index, find_unused_parameters=False)
    return DDP(model, find_unused_parameters=False)


def build_optimizer(
    model: nn.Module,
    optimizer_name: str,
    lr: float,
    weight_decay: float,
    momentum: float = 0.99,
) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    name = optimizer_name.lower()
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=momentum, nesterov=True, weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    raise ValueError("optimizer must be 'sgd' or 'adamw'")


def build_poly_scheduler(optimizer: torch.optim.Optimizer, epochs: int, power: float = 0.9):
    def lr_lambda(epoch: int) -> float:
        progress = min(max(float(epoch) / max(float(epochs), 1.0), 0.0), 1.0)
        return (1.0 - progress) ** power

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    epoch: int,
    best_score: float,
    args: Any,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": int(epoch),
            "best_score": float(best_score),
            "model": unwrap_model(model).state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "scaler": scaler.state_dict() if scaler is not None else None,
            "args": vars(args) if hasattr(args, "__dict__") else args,
        },
        path,
    )


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    scaler: Any | None = None,
    map_location: str | torch.device = "cpu",
) -> tuple[int, float]:
    try:
        checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=map_location)
    unwrap_model(model).load_state_dict(checkpoint["model"], strict=True)
    if optimizer is not None and checkpoint.get("optimizer") is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None and checkpoint.get("scheduler") is not None:
        scheduler.load_state_dict(checkpoint["scheduler"])
    if scaler is not None and checkpoint.get("scaler") is not None:
        scaler.load_state_dict(checkpoint["scaler"])
    return int(checkpoint.get("epoch", 0)) + 1, float(checkpoint.get("best_score", float("-inf")))


def append_jsonl(path: str | Path, record: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(dict(record), ensure_ascii=False, default=str) + "\n")


def write_json(path: str | Path, record: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(record), indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def current_lr(optimizer: torch.optim.Optimizer) -> float:
    return float(optimizer.param_groups[0]["lr"])


def binary_confusion_from_prob(prob: Tensor, target: Tensor, threshold: float = 0.5, target_threshold: float = 0.5) -> dict[str, float]:
    prob32 = prob.detach().to(dtype=torch.float32)
    target_bin = (target.to(device=prob.device, dtype=torch.float32) >= target_threshold).to(dtype=torch.float32)
    pred_bin = (prob32 >= threshold).to(dtype=torch.float32)
    tp = (pred_bin * target_bin).sum()
    fp = (pred_bin * (1.0 - target_bin)).sum()
    fn = ((1.0 - pred_bin) * target_bin).sum()
    tn = ((1.0 - pred_bin) * (1.0 - target_bin)).sum()
    return {
        "tp": float(tp.detach().cpu()),
        "fp": float(fp.detach().cpu()),
        "fn": float(fn.detach().cpu()),
        "tn": float(tn.detach().cpu()),
        "target_voxels": float(target_bin.sum().detach().cpu()),
        "pred_voxels": float(pred_bin.sum().detach().cpu()),
        "total_voxels": float(target_bin.numel()),
    }


def binary_confusion_from_logits(logits: Tensor, target: Tensor, threshold: float = 0.5, target_threshold: float = 0.5) -> dict[str, float]:
    return binary_confusion_from_prob(torch.sigmoid(logits), target, threshold=threshold, target_threshold=target_threshold)


def merge_confusion(total: dict[str, float], update: Mapping[str, float]) -> None:
    for key, value in update.items():
        total[key] = float(total.get(key, 0.0) + float(value))


def metrics_from_confusion(stats: Mapping[str, float], eps: float = 1e-6) -> dict[str, float]:
    tp = float(stats.get("tp", 0.0))
    fp = float(stats.get("fp", 0.0))
    fn = float(stats.get("fn", 0.0))
    tn = float(stats.get("tn", 0.0))
    target_voxels = float(stats.get("target_voxels", tp + fn))
    pred_voxels = float(stats.get("pred_voxels", tp + fp))
    total_voxels = float(stats.get("total_voxels", tp + fp + fn + tn))
    return {
        "dice": (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps),
        "iou": (tp + eps) / (tp + fp + fn + eps),
        "precision": (tp + eps) / (tp + fp + eps),
        "recall": (tp + eps) / (tp + fn + eps),
        "specificity": (tn + eps) / (tn + fp + eps),
        "fpr": (fp + eps) / (fp + tn + eps),
        "fnr": (fn + eps) / (fn + tp + eps),
        "accuracy": (tp + tn + eps) / (tp + fp + fn + tn + eps),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "target_voxels": target_voxels,
        "pred_voxels": pred_voxels,
        "target_fraction": target_voxels / max(total_voxels, eps),
        "pred_fraction": pred_voxels / max(total_voxels, eps),
    }


def binary_dice_stats_from_logits(logits: Tensor, target: Tensor, threshold: float = 0.5) -> dict[str, float]:
    stats = binary_confusion_from_logits(logits, target, threshold=threshold)
    return {
        "intersection": stats["tp"],
        "denominator": stats["pred_voxels"] + stats["target_voxels"],
        "target_voxels": stats["target_voxels"],
        "pred_voxels": stats["pred_voxels"],
    }


def soft_dice_stats_from_prob(prob: Tensor, target: Tensor) -> dict[str, float]:
    prob = prob.detach().to(dtype=torch.float32)
    target = target.to(device=prob.device, dtype=torch.float32)
    intersection = (prob * target).sum()
    denominator = prob.sum() + target.sum()
    return {
        "intersection": float(intersection.detach().cpu()),
        "denominator": float(denominator.detach().cpu()),
        "target_sum": float(target.sum().detach().cpu()),
        "pred_sum": float(prob.sum().detach().cpu()),
    }


def dice_from_stats(intersection: float, denominator: float, eps: float = 1e-6) -> float:
    return float((2.0 * intersection + eps) / (denominator + eps))


def format_seconds(seconds: float) -> str:
    seconds = int(seconds)
    hours, rem = divmod(seconds, 3600)
    minutes, sec = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{sec:02d}"


class EpochTimer:
    def __init__(self) -> None:
        self.start = time.time()

    def elapsed(self) -> str:
        return format_seconds(time.time() - self.start)
