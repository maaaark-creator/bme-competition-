from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize cached GT box sizes and suggest RetinaNet anchor shapes.")
    parser.add_argument("--cache", type=Path, default=Path("MoE/cache/patch_train"))
    parser.add_argument("--sample-limit", type=int, default=0, help="0 means use all samples.")
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--percentiles", type=str, default="10,25,50,75,90")
    return parser.parse_args()


def load_samples(cache: Path) -> list[dict]:
    samples_path = cache / "samples.jsonl"
    if not samples_path.is_file():
        raise FileNotFoundError(samples_path)
    samples = []
    with samples_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples


def resolve_npz_path(cache: Path, sample: dict) -> Path:
    for key in ("npz_path", "cache_path", "path"):
        if key in sample:
            path = Path(sample[key])
            return path if path.is_absolute() else cache / path
    if "sample_id" in sample:
        return cache / f"{sample['sample_id']}.npz"
    raise KeyError(f"Cannot resolve npz path from sample keys: {sorted(sample.keys())}")


def percentile_triplets(sizes: np.ndarray, percentiles: list[float]) -> list[tuple[float, float, float]]:
    values = np.percentile(sizes, percentiles, axis=0)
    return [tuple(float(round(v, 2)) for v in row) for row in values]


def unique_anchor_shapes(shapes: list[tuple[float, float, float]], min_size: float = 2.0) -> list[tuple[float, float, float]]:
    rounded = []
    for shape in shapes:
        item = tuple(float(max(min_size, round(v))) for v in shape)
        if item not in rounded:
            rounded.append(item)
    return rounded


def format_anchor_shapes(shapes: list[tuple[float, float, float]]) -> str:
    return ";".join(",".join(str(int(v)) if float(v).is_integer() else str(v) for v in shape) for shape in shapes)


def main() -> None:
    args = parse_args()
    samples = load_samples(args.cache)
    if args.sample_limit and args.sample_limit > 0:
        samples = samples[: args.sample_limit]

    boxes = []
    missing = 0
    empty = 0
    for sample in samples:
        npz_path = resolve_npz_path(args.cache, sample)
        if not npz_path.is_file():
            missing += 1
            continue
        with np.load(npz_path, allow_pickle=False) as npz:
            if "box_boxes" not in npz:
                missing += 1
                continue
            arr = np.asarray(npz["box_boxes"], dtype=np.float32).reshape(-1, 6)
            if arr.size == 0:
                empty += 1
                continue
            boxes.append(arr)

    if boxes:
        all_boxes = np.concatenate(boxes, axis=0)
        sizes = np.maximum(all_boxes[:, 3:6] - all_boxes[:, 0:3], 1.0)
    else:
        all_boxes = np.zeros((0, 6), dtype=np.float32)
        sizes = np.zeros((0, 3), dtype=np.float32)

    percentiles = [float(v.strip()) for v in args.percentiles.split(",") if v.strip()]
    percentile_shapes = percentile_triplets(sizes, percentiles) if len(sizes) else []
    recommended = unique_anchor_shapes(percentile_shapes)
    result = {
        "cache": str(args.cache),
        "samples_read": len(samples),
        "missing_box_npz": missing,
        "empty_box_samples": empty,
        "box_count": int(all_boxes.shape[0]),
        "axis_order": "cached box coordinates are [z1,y1,x1,z2,y2,x2] in patch tensor axes",
        "size_mean_zyx": [float(round(v, 3)) for v in sizes.mean(axis=0)] if len(sizes) else [0.0, 0.0, 0.0],
        "size_std_zyx": [float(round(v, 3)) for v in sizes.std(axis=0)] if len(sizes) else [0.0, 0.0, 0.0],
        "percentiles": percentiles,
        "percentile_shapes_zyx": percentile_shapes,
        "recommended_anchor_shapes": recommended,
        "recommended_anchor_shapes_arg": format_anchor_shapes(recommended),
    }

    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
