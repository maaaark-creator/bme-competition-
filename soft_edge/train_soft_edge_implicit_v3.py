from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from MoE.soft_edge import train_soft_edge_implicit_v2 as base_train


DEFAULTS = {
    "--output-dir": "MoE/soft_edge/runs/implicit_sdf_v3_balanced_160ep",
    "--epochs": "160",
    "--lr": "0.002",
    "--weight-decay": "0.00008",
    "--implicit-local-channels": "64",
    "--implicit-context-channels": "80",
    "--implicit-hidden-channels": "320",
    "--implicit-num-frequencies": "8",
    "--implicit-mlp-layers": "5",
    "--implicit-dropout": "0.08",
    "--dense-stride": "4",
    "--dense-loss-weight": "0.25",
    "--dense-boundary-loss-weight": "0.08",
    "--save-every": "10",
}


def apply_default_args() -> None:
    provided = set()
    for item in sys.argv[1:]:
        if item.startswith("--"):
            provided.add(item.split("=", 1)[0])
    for key, value in DEFAULTS.items():
        if key not in provided:
            sys.argv.extend([key, value])


def main() -> None:
    apply_default_args()
    base_train.main()


if __name__ == "__main__":
    main()
