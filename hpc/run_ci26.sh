#!/usr/bin/env bash

set -euo pipefail

HACK_ROOT="${HACK_ROOT:-/home/hoongte/chaoyang/others/hackthon}"
REPO_DIR="${REPO_DIR:-$HACK_ROOT/CI2026-StarterKit}"
DATA_DIR="${DATA_DIR:-$REPO_DIR/data/train_data}"
ENV_NAME="${ENV_NAME:-ci26_starter_kit}"
EXP_NAME="${EXP_NAME:-baseline_mlp}"
EXPERIMENT="${EXPERIMENT:-}"
DEVICE="${DEVICE:-cpu}"
TEAM_NAME="${TEAM_NAME:-my_team}"
EMAIL="${EMAIL:-}"
SKIP_FORECAST="${SKIP_FORECAST:-false}"

print_usage() {
  cat <<'EOF'
Usage: bash hpc/run_ci26.sh <command>

Commands:
  setup_env      Create/activate conda env and install dependencies.
  download_data  Download CI2026 dataset and extract all zip files.
  train          Train selected experiment.
  forecast_val   Run validation suite forecasts (4 files).
  evaluate_val   Evaluate validation forecasts and write JSON score.
  submit         Run test forecasts and submit to portal.
  full_val       Train + forecast_val + evaluate_val.

Environment overrides (optional):
  HACK_ROOT=/home/hoongte/chaoyang/others/hackthon
  REPO_DIR=$HACK_ROOT/CI2026-StarterKit
  DATA_DIR=$REPO_DIR/data/train_data
  ENV_NAME=ci26_starter_kit
  EXP_NAME=baseline_mlp
  EXPERIMENT=baseline_sundquist        # maps to +experiments=...
  DEVICE=cpu|cuda
  TEAM_NAME=my_team
  EMAIL=you@example.com                 # required for submit
  SKIP_FORECAST=false|true              # optional for submit
EOF
}

ensure_repo_dir() {
  if [[ ! -d "$REPO_DIR" ]]; then
    echo "[error] REPO_DIR does not exist: $REPO_DIR"
    exit 1
  fi
}

setup_conda_shell() {
  if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
  elif [[ -x "$HOME/miniconda3/bin/conda" ]]; then
    eval "$("$HOME/miniconda3/bin/conda" shell.bash hook)"
  else
    echo "[error] conda not found. Install Miniconda first."
    exit 1
  fi
}

activate_existing_env() {
  setup_conda_shell
  if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "[error] Conda env '$ENV_NAME' not found."
    echo "        Run: bash hpc/run_ci26.sh setup_env"
    exit 1
  fi
  conda activate "$ENV_NAME"
}

setup_env() {
  ensure_repo_dir
  setup_conda_shell
  cd "$REPO_DIR"

  if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
    echo "[setup] Conda env '$ENV_NAME' already exists."
  else
    echo "[setup] Creating conda env '$ENV_NAME' from environment.yml"
    conda env create -f environment.yml
  fi

  conda activate "$ENV_NAME"
  python -m pip install --upgrade pip
  python -m pip install -r requirements.txt
  python -m pip install -e .
  echo "[setup] Environment ready."
}

download_data() {
  ensure_repo_dir
  activate_existing_env
  cd "$REPO_DIR"

  python -m pip install "huggingface_hub[cli]"
  mkdir -p "$DATA_DIR"
  echo "[data] Downloading dataset to $DATA_DIR"
  hf download tobifinn/CI2026Hackathon \
    --repo-type dataset \
    --local-dir "$DATA_DIR"

  echo "[data] Extracting zip files..."
  python - <<PY
import pathlib
import zipfile

data_dir = pathlib.Path(r"$DATA_DIR")
zip_files = list(data_dir.rglob("*.zip"))
if not zip_files:
    print("[data] No zip files found. Skipping extraction.")
else:
    for zip_path in zip_files:
        target = zip_path.with_suffix("")
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as archive:
            archive.extractall(target)
        print(f"[data] Extracted {zip_path} -> {target}")
PY
}

build_experiment_args() {
  EXPERIMENT_ARGS=()
  if [[ -n "$EXPERIMENT" ]]; then
    EXPERIMENT_ARGS+=("+experiments=$EXPERIMENT")
  fi
}

run_train() {
  ensure_repo_dir
  activate_existing_env
  cd "$REPO_DIR"
  build_experiment_args

  python scripts/train.py \
    "${EXPERIMENT_ARGS[@]}" \
    "exp_name=$EXP_NAME" \
    "device=$DEVICE"
}

run_forecast_val() {
  ensure_repo_dir
  activate_existing_env
  cd "$REPO_DIR"
  build_experiment_args

  python scripts/forecast.py \
    "${EXPERIMENT_ARGS[@]}" \
    "exp_name=$EXP_NAME" \
    "device=$DEVICE" \
    "+suite=val"
}

run_evaluate_val() {
  ensure_repo_dir
  activate_existing_env
  cd "$REPO_DIR"

  mkdir -p "data/forecasts/$EXP_NAME"
  python scripts/evaluate.py \
    --prediction_dir "data/forecasts/$EXP_NAME" \
    --reference_dir "data/train_data" \
    --prefix val \
    --team_name "$TEAM_NAME" \
    --to_json \
    --output_path "data/forecasts/$EXP_NAME/val_scores.json"
}

run_submit() {
  ensure_repo_dir
  if [[ -z "$EMAIL" ]]; then
    echo "[error] EMAIL is required for submit."
    echo "        Example: EMAIL=you@example.com bash hpc/run_ci26.sh submit"
    exit 1
  fi

  activate_existing_env
  cd "$REPO_DIR"
  build_experiment_args

  python scripts/submit.py \
    "${EXPERIMENT_ARGS[@]}" \
    "exp_name=$EXP_NAME" \
    "device=$DEVICE" \
    "skip_forecast=$SKIP_FORECAST" \
    "email=$EMAIL"
}

run_full_val() {
  run_train
  run_forecast_val
  run_evaluate_val
}

if [[ $# -lt 1 ]]; then
  print_usage
  exit 1
fi

case "$1" in
  setup_env)
    setup_env
    ;;
  download_data)
    download_data
    ;;
  train)
    run_train
    ;;
  forecast_val)
    run_forecast_val
    ;;
  evaluate_val)
    run_evaluate_val
    ;;
  submit)
    run_submit
    ;;
  full_val)
    run_full_val
    ;;
  *)
    print_usage
    exit 1
    ;;
esac
