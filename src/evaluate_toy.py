from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiment_utils import write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", nargs="?", help="Path to outputs/runs/<experiment_id>")
    parser.add_argument(
        "--run-dir",
        dest="run_dir_flag",
        help="Path to outputs/runs/<experiment_id>",
    )
    args = parser.parse_args()
    value = args.run_dir_flag or args.run_dir
    if value and value.startswith("run_dir="):
        value = value.split("=", 1)[1]
    if not value:
        raise SystemExit("Provide run_dir=outputs/runs/<experiment_id> or --run-dir.")
    run_dir = Path(value)

    predictions_path = run_dir / "predictions.jsonl"
    rows = [
        json.loads(line)
        for line in predictions_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    accuracy = sum(row["score"] for row in rows) / len(rows)
    errors = [row for row in rows if row["score"] == 0]
    payload = {
        "experiment_id": run_dir.name,
        "accuracy": accuracy,
        "num_predictions": len(rows),
        "num_errors": len(errors),
        "bad_cases": errors[:5],
    }
    write_json(run_dir / "eval_results.json", payload)
    print(f"Evaluation complete: {run_dir / 'eval_results.json'}")


if __name__ == "__main__":
    main()
