#!/usr/bin/env bash
#SBATCH --job-name=ci26_cnn_sweep
#SBATCH --output=/home/hoongte/chaoyang/others/hackthon/logs/ci26_cnn_sweep_%A_%a.out
#SBATCH --error=/home/hoongte/chaoyang/others/hackthon/logs/ci26_cnn_sweep_%A_%a.err
#SBATCH --account=ai
#SBATCH --partition=gpu
# If gpumedium hits QOSGrpGRES (array tasks stuck PD), use gpushort or gpulong.
#SBATCH --qos=gpushort
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --array=0-5

set -euo pipefail

HACK_ROOT="/home/hoongte/chaoyang/others/hackthon"
REPO_DIR="$HACK_ROOT/CI2026-StarterKit"
IDX="${SLURM_ARRAY_TASK_ID}"

# Small-scale sweep:
# lr in [2e-4, 4e-4, 6e-4]
# weight_decay in [0, 5e-5]
LRS=("2e-4" "4e-4" "6e-4" "2e-4" "4e-4" "6e-4")
WDS=("0.0"  "0.0"  "0.0"  "5e-5" "5e-5" "5e-5")

LR="${LRS[$IDX]}"
WD="${WDS[$IDX]}"
EXP_NAME="baseline_cnn_sweep_${IDX}"

mkdir -p "$HACK_ROOT/logs"
cd "$REPO_DIR"

eval "$(conda shell.bash hook)"
conda activate ci26_starter_kit

GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | sed -n '1p')"
echo "[info] Allocated GPU: ${GPU_NAME}"
if [[ "$GPU_NAME" != *"H100"* ]]; then
  echo "[error] Expected H100 GPU, got: ${GPU_NAME}" >&2
  exit 1
fi

echo "[info] Sweep index=$IDX exp_name=$EXP_NAME lr=$LR wd=$WD"

python scripts/train.py \
  +experiments=baseline_cnn \
  exp_name="$EXP_NAME" \
  device=cuda \
  n_epochs=15 \
  batch_size=64 \
  learning_rate="$LR" \
  model.weight_decay="$WD" \
  seed=42

python scripts/forecast.py \
  +experiments=baseline_cnn \
  exp_name="$EXP_NAME" \
  device=cuda \
  +suite=val

python scripts/evaluate.py \
  --prediction_dir "data/forecasts/$EXP_NAME" \
  --reference_dir "data/train_data" \
  --prefix val \
  --to_json \
  --team_name my_team \
  --output_path "data/forecasts/$EXP_NAME/val_scores.json"

python - <<PY
import json
from pathlib import Path

score_path = Path("data/forecasts") / "$EXP_NAME" / "val_scores.json"
meta_path = Path("data/forecasts") / "$EXP_NAME" / "search_meta.json"
scores = json.loads(score_path.read_text())
payload = {
    "exp_name": "$EXP_NAME",
    "search_idx": int("$IDX"),
    "learning_rate": "$LR",
    "weight_decay": "$WD",
    "n_epochs": 15,
    "batch_size": 64,
    "seed": 42,
    **scores,
}
meta_path.write_text(json.dumps(payload, indent=2))
print("[result]", json.dumps(payload))
PY

echo "[info] Completed sweep run: $EXP_NAME"
