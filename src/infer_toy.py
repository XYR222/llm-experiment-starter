from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--x1", type=float, required=True)
    parser.add_argument("--x2", type=float, required=True)
    args = parser.parse_args()

    model = json.loads((Path(args.run_dir) / "model.json").read_text(encoding="utf-8"))
    weights = np.array(model["weights"])
    bias = float(model["bias"])
    prob = 1.0 / (1.0 + np.exp(-(np.array([args.x1, args.x2]) @ weights + bias)))
    print({"probability": float(prob), "prediction": int(prob >= 0.5)})


if __name__ == "__main__":
    main()
