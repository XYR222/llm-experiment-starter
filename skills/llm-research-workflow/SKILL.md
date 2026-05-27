---
name: llm-research-workflow
description: Use when Codex needs to create, run, repair, or review a reproducible LLM research experiment workflow based on GitHub, Hydra/OmegaConf configs, W&B tracking, conda environments, saved run artifacts, and Markdown experiment reports. Trigger for requests about new research repos, experiment management, Hydra config groups, W&B logging, LLM SFT/LoRA experiment templates, reproducibility checks, experiment reports, or weekly research summaries.
---

# LLM Research Workflow

## Core Workflow

Use the repository's existing patterns first. If starting a new project, create the standard structure from `references/repo-template.md`.

For every experiment:

1. State the hypothesis in an issue, notes file, or report before the full run.
2. Put all experiment differences in Hydra configs or command-line overrides.
3. Save the resolved config, Git commit, metrics, predictions, and notes under `outputs/runs/<experiment_id>/`.
4. Log metrics to W&B; use offline mode when credentials or network are unavailable.
5. Generate a Markdown report and update the experiment log with the conclusion.

## Required Run Artifacts

Treat a run as incomplete until these files exist:

- `config.yaml`
- `git_commit.txt`
- `metrics.json`
- `predictions.jsonl` when evaluation or generation is involved
- `notes.md`
- `report.md` or a linked Markdown experiment report

If the user asks for a review, check these artifacts before judging the experiment.

## Hydra Rules

- Keep `configs/config.yaml` as the composition root.
- Split configs into `model/`, `data/`, `train/`, `eval/`, and `tracking/`.
- Do not hard-code research parameters inside training scripts.
- Prefer command-line overrides for sweeps, for example `train.learning_rate=1e-4 seed=123`.
- Save the fully resolved config at runtime with OmegaConf.

## W&B Rules

- Default to `tracking.mode=offline` for examples and CI.
- Use `tracking.mode=online` only when the user asks to sync or has logged in.
- Log scalar metrics, hyperparameters, and run identity.
- Do not upload raw sensitive datasets unless the user explicitly confirms that is allowed.

## Reporting Rules

Every Markdown report should include:

- Hypothesis
- Git commit and resolved config path
- Data/model version or hash when available
- Key metrics
- Representative bad cases
- Conclusion: keep, retry, scale up, or discard

Update `reports/experiment_log.md` after meaningful runs and `reports/weekly_summary.md` when asked for a weekly synthesis.

## Real LLM Training

For actual SFT/LoRA work, prefer the existing LLM skeleton and require the user or repo to provide:

- Model name and revision
- Dataset path and version/hash
- Prompt/text field
- LoRA rank, alpha, dropout, and target modules
- Batch size, gradient accumulation, learning rate, seed, and max length

Run a small sanity check before any long GPU job.

## References

- Read `references/repo-template.md` when creating or repairing a repository structure.
