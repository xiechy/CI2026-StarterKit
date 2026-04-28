#!/usr/bin/env bash
#SBATCH --job-name=ci26_cnn_v2
#SBATCH --output=/home/hoongte/chaoyang/others/hackthon/logs/ci26_cnn_v2_%j.out
#SBATCH --error=/home/hoongte/chaoyang/others/hackthon/logs/ci26_cnn_v2_%j.err
#SBATCH --account=ai
#SBATCH --partition=gpu
#SBATCH --qos=gpushort
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=04:00:00

set -euo pipefail

HACK_ROOT="/home/hoongte/chaoyang/others/hackthon"
REPO_DIR="$HACK_ROOT/CI2026-StarterKit"
EXP_NAME="baseline_cnn_v2_h100"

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

python scripts/train.py \
  +experiments=baseline_cnn_v2 \
  exp_name="$EXP_NAME" \
  device=cuda

python scripts/forecast.py \
  +experiments=baseline_cnn_v2 \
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

echo "[info] Completed experiment: $EXP_NAME"
