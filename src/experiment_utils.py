from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf


def make_experiment_id(cfg: DictConfig) -> str:
    date = datetime.now().strftime("%Y%m%d")
    parts = [
        date,
        str(cfg.experiment.task),
        str(cfg.model.name),
        str(cfg.data.name),
        str(cfg.train.name),
        str(cfg.experiment.name),
        str(cfg.experiment.owner),
    ]
    return "_".join(clean_part(part) for part in parts if part)


def clean_part(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "-" for ch in value).strip("-")


def prepare_run_dir(cfg: DictConfig) -> Path:
    run_dir = Path(cfg.output_dir) / make_experiment_id(cfg)
    run_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config=cfg, f=run_dir / "config.yaml")
    (run_dir / "git_commit.txt").write_text(get_git_commit() + "\n", encoding="utf-8")
    notes = run_dir / "notes.md"
    if not notes.exists():
        notes.write_text(default_notes(cfg), encoding="utf-8")
    return run_dir


def get_git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except Exception:
        return "uncommitted-or-not-a-git-repo"


def default_notes(cfg: DictConfig) -> str:
    return (
        f"# Notes: {cfg.experiment.name}\n\n"
        "## Hypothesis\n"
        "- Fill in the experiment hypothesis before the full run.\n\n"
        "## Conclusion\n"
        "- Fill in the conclusion after evaluation.\n"
    )


def write_json(path: Path, payload: dict[str, Any] | list[dict[str, Any]]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def setup_wandb(cfg: DictConfig, run_dir: Path):
    os.environ.setdefault("WANDB_MODE", str(cfg.tracking.mode))
    try:
        import wandb

        run = wandb.init(
            project=cfg.tracking.project,
            entity=cfg.tracking.entity,
            name=run_dir.name,
            config=OmegaConf.to_container(cfg, resolve=True),
            dir=str(run_dir),
            mode=cfg.tracking.mode,
        )
        return run
    except Exception as exc:
        print(f"W&B disabled: {exc}")
        return None
