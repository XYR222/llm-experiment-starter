param(
    [string]$Name = "demo_toy_run"
)

python src/train_toy.py experiment.name=$Name
