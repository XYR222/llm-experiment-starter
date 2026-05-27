param(
    [Parameter(Mandatory=$true)]
    [string]$RunDir
)

python src/evaluate_toy.py --run-dir $RunDir
python scripts/make_report.py --run-dir $RunDir
python scripts/check_run.py --run-dir $RunDir
