#!/usr/bin/env bash
#SBATCH --job-name=ci26_cnn_ls
#SBATCH --output=/home/hoongte/chaoyang/others/hackthon/logs/ci26_cnn_long_seed_%A_%a.out
#SBATCH --error=/home/hoongte/chaoyang/others/hackthon/logs/ci26_cnn_long_seed_%A_%a.err
#SBATCH --account=ai
#SBATCH --partition=gpu
#SBATCH --qos=gpumedium
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=01:30:00
#SBATCH --array=0-2

set -euo pipefail

# Multi-seed array for ensemble.
# Reuses long_main config exactly (lr=7e-4, wd=0, bs=64, baseline cnn arch,
# 80 epochs) but with seeds {0, 1, 7} so the resulting forecasts are
# independent of the existing seed=42 run (long_main_h100). After all 3
# tasks finish, hpc/ensemble_eval.py will average the 4 forecasts (these
# 3 seeds + long_main's seed=42) and re-evaluate.

HACK_ROOT="/home/hoongte/chaoyang/others/hackthon"
REPO_DIR="$HACK_ROOT/CI2026-StarterKit"
IDX="${SLURM_ARRAY_TASK_ID}"

SEEDS=(0 1 7)
SEED="${SEEDS[$IDX]}"

EXP_NAME="baseline_cnn_long_seed${SEED}_h100"
N_EPOCHS=80
BATCH_SIZE=64
LEARNING_RATE="7e-4"
WEIGHT_DECAY="0.0"
BEST_THRESHOLD="0.99"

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

echo "[info] Long seed run: idx=$IDX seed=$SEED exp_name=$EXP_NAME lr=$LEARNING_RATE wd=$WEIGHT_DECAY n_epochs=$N_EPOCHS batch_size=$BATCH_SIZE best_threshold=$BEST_THRESHOLD"

python scripts/train.py \
  +experiments=baseline_cnn \
  exp_name="$EXP_NAME" \
  device=cuda \
  n_epochs="$N_EPOCHS" \
  batch_size="$BATCH_SIZE" \
  learning_rate="$LEARNING_RATE" \
  model.weight_decay="$WEIGHT_DECAY" \
  model.best_threshold="$BEST_THRESHOLD" \
  seed="$SEED"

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

EXP_NAME="$EXP_NAME" \
N_EPOCHS="$N_EPOCHS" \
BATCH_SIZE="$BATCH_SIZE" \
LEARNING_RATE="$LEARNING_RATE" \
WEIGHT_DECAY="$WEIGHT_DECAY" \
BEST_THRESHOLD="$BEST_THRESHOLD" \
SEED="$SEED" \
NOTES="long_seed${SEED}: long_main repeated with seed=$SEED (for ensemble)" \
python hpc/write_run_meta.py

echo "[info] Completed long_seed run: $EXP_NAME"
