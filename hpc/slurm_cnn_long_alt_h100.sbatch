#!/usr/bin/env bash
#SBATCH --job-name=ci26_cnn_la
#SBATCH --output=/home/hoongte/chaoyang/others/hackthon/logs/ci26_cnn_long_alt_%j.out
#SBATCH --error=/home/hoongte/chaoyang/others/hackthon/logs/ci26_cnn_long_alt_%j.err
#SBATCH --account=ai
#SBATCH --partition=gpu
#SBATCH --qos=gpushort
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=02:00:00

set -euo pipefail

# Long-training "alt" run -- most stable adjacent variant of long_main.
# Identical to long_main except for adding mild weight decay (wd=5e-5),
# which matches sweep2_5 (lr=7e-4, wd=5e-5, n_epochs=30, val_score=0.21640)
# -- the second-best stage-2 setting. Tests whether light regularization
# helps when training extends to 80 epochs. Trains only on `train.zarr`.

HACK_ROOT="/home/hoongte/chaoyang/others/hackthon"
REPO_DIR="$HACK_ROOT/CI2026-StarterKit"

EXP_NAME="baseline_cnn_long_alt_h100"
N_EPOCHS=80
BATCH_SIZE=64
LEARNING_RATE="7e-4"
WEIGHT_DECAY="5e-5"
BEST_THRESHOLD="0.99"
SEED=42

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

echo "[info] Long run: exp_name=$EXP_NAME lr=$LEARNING_RATE wd=$WEIGHT_DECAY n_epochs=$N_EPOCHS batch_size=$BATCH_SIZE seed=$SEED best_threshold=$BEST_THRESHOLD"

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
NOTES="long_alt: long_main + light weight decay (wd=5e-5) at 80 epochs" \
python hpc/write_run_meta.py

echo "[info] Completed long run: $EXP_NAME"
