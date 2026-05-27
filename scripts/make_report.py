from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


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
    metrics = load_json(run_dir / "metrics.json")
    eval_results = load_json(run_dir / "eval_results.json")
    git_commit = (run_dir / "git_commit.txt").read_text(encoding="utf-8").strip()

    report = f"""# Experiment Report: {run_dir.name}

## Hypothesis
- Fill in the hypothesis from the issue or experiment card.

## Setup
- Run directory: `{run_dir}`
- Git commit: `{git_commit}`
- Config: `{run_dir / "config.yaml"}`

## Metrics
```json
{json.dumps(metrics, indent=2, ensure_ascii=False)}
```

## Evaluation
```json
{json.dumps(eval_results, indent=2, ensure_ascii=False)}
```

## Bad Cases
- Inspect `{run_dir / "predictions.jsonl"}` and summarize representative failures.

## Conclusion
- Fill in the decision: keep, retry, scale up, or discard.
"""
    (run_dir / "report.md").write_text(report, encoding="utf-8")
    print(f"Report written: {run_dir / 'report.md'}")


if __name__ == "__main__":
    main()
