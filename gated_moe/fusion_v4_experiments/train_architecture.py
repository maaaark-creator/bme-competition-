from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from MoE.gated_moe.fusion_v4_experiments.architectures import build_fusion_architecture
from MoE.gated_moe.fusion_v4_experiments import train_base as base_train


def consume_fusion_arch() -> str:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--fusion-arch",
        choices=("residual", "softmax", "cot", "cot_v2", "cot_residual"),
        default="residual",
    )
    known, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0], *remaining]
    return str(known.fusion_arch)


def main() -> None:
    fusion_arch = consume_fusion_arch()
    original_parse_args = base_train.parse_args

    def parse_args_with_fusion_arch() -> argparse.Namespace:
        args = original_parse_args()
        args.fusion_arch = fusion_arch
        return args

    def build_selected_fusion(**kwargs):
        return build_fusion_architecture(fusion_arch, **kwargs)

    base_train.parse_args = parse_args_with_fusion_arch
    base_train.EdgeBaseNegativeResidualFusion3D = build_selected_fusion
    base_train.main()


if __name__ == "__main__":
    main()
