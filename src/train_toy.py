from __future__ import annotations

import random

import hydra
import numpy as np
from omegaconf import DictConfig

from experiment_utils import append_jsonl, prepare_run_dir, setup_wandb, write_json


def make_dataset(n: int, noise: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    logits = x[:, 0] * 1.6 - x[:, 1] * 1.1 + rng.normal(scale=noise, size=n)
    y = (logits > 0).astype(np.float64)
    return x, y


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    run_dir = prepare_run_dir(cfg)
    wandb_run = setup_wandb(cfg, run_dir)

    x_train, y_train = make_dataset(cfg.data.num_train, cfg.data.noise, cfg.seed)
    x_eval, y_eval = make_dataset(cfg.data.num_eval, cfg.data.noise, cfg.seed + 1)

    weights = np.zeros(cfg.model.input_dim)
    bias = 0.0
    history = []

    for epoch in range(int(cfg.train.epochs)):
        logits = x_train @ weights + bias
        probs = sigmoid(logits)
        error = probs - y_train
        grad_w = x_train.T @ error / len(x_train)
        grad_b = float(error.mean())
        weights -= float(cfg.train.learning_rate) * grad_w
        bias -= float(cfg.train.learning_rate) * grad_b

        train_loss = float(
            -(y_train * np.log(probs + 1e-8) + (1 - y_train) * np.log(1 - probs + 1e-8)).mean()
        )
        eval_probs = sigmoid(x_eval @ weights + bias)
        eval_pred = (eval_probs >= 0.5).astype(np.float64)
        eval_accuracy = float((eval_pred == y_eval).mean())
        row = {"epoch": epoch + 1, "train/loss": train_loss, "eval/accuracy": eval_accuracy}
        history.append(row)
        if wandb_run is not None:
            wandb_run.log(row)

    predictions = []
    final_probs = sigmoid(x_eval @ weights + bias)
    final_pred = (final_probs >= 0.5).astype(int)
    for idx, (features, ref, pred, prob) in enumerate(
        zip(x_eval, y_eval, final_pred, final_probs, strict=True)
    ):
        predictions.append(
            {
                "id": f"toy_eval_{idx:03d}",
                "features": [float(v) for v in features],
                "reference": int(ref),
                "prediction": int(pred),
                "score": int(pred == ref),
                "probability": float(prob),
                "error_type": None if pred == ref else "classification_error",
            }
        )

    metrics = {
        "experiment_id": run_dir.name,
        "final_train_loss": history[-1]["train/loss"],
        "eval_accuracy": history[-1]["eval/accuracy"],
        "epochs": int(cfg.train.epochs),
        "num_train": int(cfg.data.num_train),
        "num_eval": int(cfg.data.num_eval),
    }
    write_json(run_dir / "metrics.json", metrics)
    write_json(run_dir / "training_history.json", history)
    append_jsonl(run_dir / "predictions.jsonl", predictions)
    write_json(run_dir / "model.json", {"weights": weights.tolist(), "bias": bias})

    if wandb_run is not None:
        wandb_run.summary.update(metrics)
        wandb_run.finish()

    print(f"Run complete: {run_dir}")


if __name__ == "__main__":
    main()
