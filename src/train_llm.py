from __future__ import annotations

import hydra
from omegaconf import DictConfig

from experiment_utils import prepare_run_dir, setup_wandb


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    run_dir = prepare_run_dir(cfg)
    wandb_run = setup_wandb(cfg, run_dir)

    try:
        from datasets import load_dataset
        from peft import LoraConfig, get_peft_model
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise SystemExit(
            "Install optional LLM dependencies from environment.yaml before running train_llm.py."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model.model_name_or_path,
        revision=cfg.model.revision,
        trust_remote_code=cfg.model.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = load_dataset("json", data_files=str(cfg.data.path), split="train")
    if cfg.data.max_samples:
        dataset = dataset.select(range(min(int(cfg.data.max_samples), len(dataset))))

    def tokenize(batch):
        tokens = tokenizer(
            batch[cfg.data.text_field],
            truncation=True,
            max_length=int(cfg.model.max_length),
            padding="max_length",
        )
        tokens["labels"] = tokens["input_ids"].copy()
        return tokens

    tokenized = dataset.map(tokenize, batched=True, remove_columns=dataset.column_names)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model.model_name_or_path,
        revision=cfg.model.revision,
        trust_remote_code=cfg.model.trust_remote_code,
    )
    lora_config = LoraConfig(
        r=int(cfg.train.lora_r),
        lora_alpha=int(cfg.train.lora_alpha),
        lora_dropout=float(cfg.train.lora_dropout),
        target_modules=list(cfg.train.target_modules),
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    training_args = TrainingArguments(
        output_dir=str(run_dir / "checkpoints"),
        learning_rate=float(cfg.train.learning_rate),
        per_device_train_batch_size=int(cfg.train.per_device_train_batch_size),
        gradient_accumulation_steps=int(cfg.train.gradient_accumulation_steps),
        num_train_epochs=float(cfg.train.num_train_epochs),
        warmup_ratio=float(cfg.train.warmup_ratio),
        max_steps=int(cfg.train.max_steps),
        logging_steps=10,
        save_strategy="epoch",
        report_to=["wandb"] if cfg.tracking.mode == "online" else [],
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=tokenized)
    trainer.train()
    trainer.save_model(str(run_dir / "final_model"))

    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
