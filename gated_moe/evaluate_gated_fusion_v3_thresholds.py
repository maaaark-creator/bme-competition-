from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import Tensor

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from MoE.box.train_box_roi import _parse_anchor_shapes, _parse_float_tuple
from MoE.gated_moe.gated_fusion_v3 import DualBaseGatedFusion3D
from MoE.gated_moe.train_gated_fusion_v3 import build_frozen_experts, run_frozen_experts
from MoE.train_common import (
    binary_confusion_from_prob,
    cleanup_distributed,
    configure_torch,
    init_distributed,
    is_main_process,
    load_checkpoint,
    make_cached_dataloader,
    merge_confusion,
    metrics_from_confusion,
    move_to_device,
    write_json,
)


def parse_float_list(value: str) -> tuple[float, ...]:
    items = tuple(float(v.strip()) for v in value.split(",") if v.strip())
    if not items:
        raise argparse.ArgumentTypeError("expected comma-separated thresholds")
    return items


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate v3 gated fusion thresholds on cached validation patches.")
    parser.add_argument("--val-cache", type=Path, default=Path("MoE/cache/patch_val"))
    parser.add_argument("--plans-json", type=Path, default=Path("data/nnUNetPlans.json"))
    parser.add_argument("--configuration", type=str, default="3d_fullres")
    parser.add_argument("--fusion-ckpt", type=Path, required=True)
    parser.add_argument("--normal-ckpt", type=Path, required=True)
    parser.add_argument("--soft-ckpt", type=Path, required=True)
    parser.add_argument("--edge-ckpt", type=Path, required=True)
    parser.add_argument("--box-ckpt", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, default=Path("MoE/gated_moe/runs/dualbase_residual_gate_20ep/threshold_sweep.json"))

    parser.add_argument("--thresholds", type=parse_float_list, default=parse_float_list("0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70"))
    parser.add_argument("--min-component-voxels", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--gate-hidden-channels", type=int, default=32)
    parser.add_argument("--soft-sdf-scale", type=float, default=4.0)
    parser.add_argument("--soft-occupancy-weight", type=float, default=0.30)
    parser.add_argument("--soft-adapter-delta-scale", type=float, default=1.0)
    parser.add_argument("--box-logit-scale", type=float, default=0.25)
    parser.add_argument("--refine-delta-scale", type=float, default=1.5)
    parser.add_argument("--correction-dropout", type=float, default=0.0)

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


def filter_small_components(prob: Tensor, threshold: float, min_component_voxels: int) -> Tensor:
    pred = (prob.detach().float() >= threshold).to(dtype=torch.float32)
    if min_component_voxels <= 1:
        return pred
    try:
        from scipy import ndimage as ndi
    except ImportError:
        return pred

    pred_np = pred.cpu().numpy()
    filtered = np.zeros_like(pred_np, dtype=np.float32)
    for b in range(pred_np.shape[0]):
        mask = pred_np[b, 0] > 0.5
        labeled, num = ndi.label(mask)
        for label in range(1, num + 1):
            component = labeled == label
            if int(component.sum()) >= min_component_voxels:
                filtered[b, 0][component] = 1.0
    return torch.from_numpy(filtered).to(device=prob.device, dtype=prob.dtype)


def main() -> None:
    args = parse_args()
    distributed, device, _, _, world_size = init_distributed()
    if distributed:
        raise RuntimeError("threshold sweep is intended for a single process/GPU job")
    configure_torch()

    val_loader, _, val_size = make_cached_dataloader(
        args.val_cache,
        target_groups=("normal",),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        distributed=False,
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
    load_checkpoint(args.fusion_ckpt, fusion_model, optimizer=None, scheduler=None, scaler=None, map_location=device)
    fusion_model.eval()

    confusion_by_threshold = {str(threshold): {} for threshold in args.thresholds}
    gate_sums = {name: 0.0 for name in ("seg", "edge", "soft", "box", "refine")}
    base_alpha_sum = 0.0
    steps = 0

    with torch.no_grad():
        for batch in val_loader:
            batch = move_to_device(batch, device)
            image = batch["image"]
            target = batch["targets"]["normal_seg"]["seg"]
            evidence = run_frozen_experts(experts, image, device, args)
            outputs = fusion_model(image, evidence)
            prob = outputs["final_prob"].detach()

            for threshold in args.thresholds:
                if args.min_component_voxels > 0:
                    pred_prob = filter_small_components(prob, threshold, args.min_component_voxels)
                    stats = binary_confusion_from_prob(pred_prob, target, threshold=0.5)
                else:
                    stats = binary_confusion_from_prob(prob, target, threshold=threshold)
                merge_confusion(confusion_by_threshold[str(threshold)], stats)

            gates = outputs["residual_gates"].detach().float().mean(dim=(0, 2, 3, 4)).cpu().tolist()
            for name, value in zip(gate_sums.keys(), gates, strict=True):
                gate_sums[name] += float(value)
            base_alpha_sum += float(outputs["base_alpha"].detach().float().mean().cpu())
            steps += 1

    threshold_metrics = {
        threshold: metrics_from_confusion(stats)
        for threshold, stats in confusion_by_threshold.items()
    }
    best_threshold, best_metrics = max(threshold_metrics.items(), key=lambda item: item[1]["dice"])
    result = {
        "fusion_ckpt": str(args.fusion_ckpt),
        "val_cache": str(args.val_cache),
        "val_size": val_size,
        "thresholds": list(args.thresholds),
        "min_component_voxels": args.min_component_voxels,
        "best_threshold": float(best_threshold),
        "best_metrics": best_metrics,
        "threshold_metrics": threshold_metrics,
        "gate_mean": {key: value / max(steps, 1) for key, value in gate_sums.items()},
        "base_alpha_mean": base_alpha_sum / max(steps, 1),
        "steps": steps,
        "world_size": world_size,
    }
    if is_main_process():
        print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
        write_json(args.output_json, result)
    cleanup_distributed()


if __name__ == "__main__":
    main()

