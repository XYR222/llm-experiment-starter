# Repository Template

Use this layout for a new LLM research repository:

```text
configs/
  config.yaml
  model/
  data/
  train/
  eval/
  tracking/
src/
  train_toy.py
  evaluate_toy.py
  infer_toy.py
  train_llm.py
  experiment_utils.py
scripts/
  make_report.py
  check_run.py
reports/
  experiment_log.md
  weekly_summary.md
outputs/runs/
.github/
  ISSUE_TEMPLATE/
  workflows/
```

Default to a lightweight toy workflow that runs without GPU. Keep real LLM training as a separate skeleton so first-time setup remains reliable.

Minimum commands:

```bash
conda env create -f environment.yaml
conda activate llm-exp
python src/train_toy.py experiment.name=demo_toy_run
python src/evaluate_toy.py run_dir=outputs/runs/<experiment_id>
python scripts/make_report.py run_dir=outputs/runs/<experiment_id>
python scripts/check_run.py run_dir=outputs/runs/<experiment_id>
```

Run IDs should include date, task, model, data, train method, experiment name, and owner.
