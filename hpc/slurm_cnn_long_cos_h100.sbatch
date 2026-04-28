#!/usr/bin/env bash
#SBATCH --job-name=ci26_cnn_lc
#SBATCH --output=/home/hoongte/chaoyang/others/hackthon/logs/ci26_cnn_long_cos_%j.out
#SBATCH --error=/home/hoongte/chaoyang/others/hackthon/logs/ci26_cnn_long_cos_%j.err
#SBATCH --account=ai
#SBATCH --partition=gpu
#SBATCH --qos=gpushort
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=02:00:00

set -euo pipefail

# Cosine-LR variant of long_main.
# Motivation: long_main hit best val_loss=0.07456 at epoch 66/80 with
# constant lr=7e-4, then plateaued while train_loss kept decreasing
# (clear sign optimizer can't fine-tune at this lr). Cosine annealing to
# eta_min=1e-5 should let it settle into a tighter minimum.
# Architecture and other hyperparams identical to long_main:
#   baseline cnn (hidden=128, n_blocks=4), wd=0, bs=64, seed=42, 80 epochs.

HACK_ROOT="/home/hoongte/chaoyang/others/hackthon"
REPO_DIR="$HACK_ROOT/CI2026-StarterKit"

EXP_NAME="baseline_cnn_long_cos_h100"
N_EPOCHS=80
BATCH_SIZE=64
LEARNING_RATE="7e-4"
WEIGHT_DECAY="0.0"
BEST_THRESHOLD="0.99"
SEED=42
ETA_MIN="1e-5"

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

echo "[info] Cosine long run: exp_name=$EXP_NAME lr=$LEARNING_RATE wd=$WEIGHT_DECAY n_epochs=$N_EPOCHS batch_size=$BATCH_SIZE seed=$SEED best_threshold=$BEST_THRESHOLD eta_min=$ETA_MIN"

# Train: baseline cnn arch + cosine LR via CLI overrides.
# `+key=value` adds new keys (lr_scheduler, _recursive_) to the model config.
python scripts/train.py \
  +experiments=baseline_cnn \
  exp_name="$EXP_NAME" \
  device=cuda \
  n_epochs="$N_EPOCHS" \
  batch_size="$BATCH_SIZE" \
  learning_rate="$LEARNING_RATE" \
  model.weight_decay="$WEIGHT_DECAY" \
  model.best_threshold="$BEST_THRESHOLD" \
  +model._recursive_=false \
  +model.lr_scheduler._target_=torch.optim.lr_scheduler.CosineAnnealingLR \
  +model.lr_scheduler.T_max="$N_EPOCHS" \
  +model.lr_scheduler.eta_min="$ETA_MIN" \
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
NOTES="long_cos: long_main + cosine LR (T_max=$N_EPOCHS, eta_min=$ETA_MIN)" \
python hpc/write_run_meta.py

echo "[info] Completed long_cos run: $EXP_NAME"
