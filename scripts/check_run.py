from __future__ import annotations

import argparse
from pathlib import Path


REQUIRED = [
    "config.yaml",
    "git_commit.txt",
    "metrics.json",
    "predictions.jsonl",
    "notes.md",
    "report.md",
]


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
    missing = [name for name in REQUIRED if not (run_dir / name).exists()]
    if missing:
        raise SystemExit(f"Missing required files in {run_dir}: {', '.join(missing)}")
    print(f"Run is reproducible enough to review: {run_dir}")


if __name__ == "__main__":
    main()
