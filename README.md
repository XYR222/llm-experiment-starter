# LLM Experiment Starter

一个面向大模型研究的实验管理模板，固定使用 **GitHub + Hydra/OmegaConf + W&B + conda + Markdown 实验报告**。

默认示例是无 GPU 可运行的 toy experiment；真实 LLM SFT/LoRA 训练入口作为骨架保留，等你替换模型和数据后再启用。

## Quickstart

```bash
conda env create -f environment.yaml
conda activate llm-exp

# 可选：如果要同步到 W&B 云端
wandb login

python src/train_toy.py experiment.name=demo_toy_run
python src/evaluate_toy.py run_dir=outputs/runs/<experiment_id>
python scripts/make_report.py run_dir=outputs/runs/<experiment_id>
python scripts/check_run.py run_dir=outputs/runs/<experiment_id>
```

运行后，每个实验都会生成：

```text
outputs/runs/<experiment_id>/
├── config.yaml
├── git_commit.txt
├── metrics.json
├── predictions.jsonl
├── notes.md
└── report.md
```

## Repository Layout

```text
configs/                 Hydra 配置组
src/train_toy.py          默认可运行 toy 训练
src/evaluate_toy.py       toy 评测
src/infer_toy.py          toy 推理
src/train_llm.py          Transformers/PEFT LLM 训练骨架
scripts/                  常用运行和检查脚本
reports/                  实验日志、周报、报告模板
skills/                   Codex skill 仓库副本
.github/                  Issue、PR 模板和 CI
```

## Experiment Lifecycle

1. 在 GitHub issue 写清楚实验假设。
2. 新建分支，例如 `exp/ray-lora-rank`。
3. 用 Hydra 配置或命令行覆盖参数，不复制脚本。
4. 先跑 toy 或小规模 sanity check。
5. 正式运行训练和评测，保存配置、代码版本、指标、预测和 notes。
6. 生成 Markdown 报告，把结论写进 `reports/experiment_log.md`。
7. 通过 PR review 配置、代码和实验结论。

## Hydra Examples

```bash
python src/train_toy.py experiment.name=lr_sweep train.learning_rate=0.05 seed=123
python src/train_toy.py model=toy_linear data=toy_binary train=toy_fast tracking.mode=offline
```

## W&B

默认配置是 `tracking.mode=offline`，所以未登录也可以跑通。同步到云端时：

```bash
wandb login
python src/train_toy.py tracking.mode=online tracking.project=llm-experiment-starter
```

## Real LLM Skeleton

`src/train_llm.py` 展示了真实大模型 SFT/LoRA 训练入口应如何组织：

```bash
python src/train_llm.py model=qwen25_05b data=alpaca_sample train=lora tracking.mode=online
```

首次启用前请确认：

- 已安装 `transformers`、`datasets`、`peft`、`accelerate`、`torch`。
- `configs/model/*.yaml` 中的模型名和 revision 固定。
- `configs/data/*.yaml` 中的数据路径、样本数、hash 或数据版本填写完整。
- LoRA rank、alpha、target modules、batch size、gradient accumulation 都经过 review。

## Branch and PR Rules

- `main`：稳定、可复现代码。
- `dev`：日常开发。
- `exp/<name>`：个人实验分支。
- `fix/<name>`：bug 修复分支。

PR 必须说明实验目的、主要改动、如何运行、预期影响，以及是否影响旧实验复现。配置文件也必须 review。

## Codex Skill

本仓库附带 `skills/llm-research-workflow`。同时建议把它安装到 Codex 全局 skills 目录：

```text
C:\Users\谢阳睿\.codex\skills\llm-research-workflow
```

之后你可以直接要求 Codex 使用这个 workflow 创建新研究项目、跑实验、生成报告和检查复现记录。
