#!/usr/bin/env bash
#SBATCH --job-name=ci26_cnn_p2
#SBATCH --output=/home/hoongte/chaoyang/others/hackthon/logs/ci26_cnn_pack2_%A_%a.out
#SBATCH --error=/home/hoongte/chaoyang/others/hackthon/logs/ci26_cnn_pack2_%A_%a.err
#SBATCH --account=ai
#SBATCH --partition=gpu
#SBATCH --qos=gpumedium
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=01:30:00
#SBATCH --array=0-3

set -euo pipefail

# Pack 2: baseline cnn architecture (hidden=128, n_blocks=4) at the
# long_main hyperparameters (lr=7e-4, wd=0, bs=64, 80 epochs), with a
# fresh batch of seeds (11, 23, 99, 2024) to extend the seed-ensemble
# pool from 4 to 8 baseline-arch members.

HACK_ROOT="/home/hoongte/chaoyang/others/hackthon"
REPO_DIR="$HACK_ROOT/CI2026-StarterKit"
IDX="${SLURM_ARRAY_TASK_ID}"

SEEDS=(11 23 99 2024)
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

echo "[info] Pack2 seed run: idx=$IDX seed=$SEED exp_name=$EXP_NAME"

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
NOTES="long_seed${SEED} (pack2): long_main repeated with seed=$SEED" \
python hpc/write_run_meta.py

echo "[info] Completed pack2 seed run: $EXP_NAME"
