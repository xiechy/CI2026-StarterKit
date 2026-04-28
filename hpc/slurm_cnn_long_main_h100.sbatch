#!/usr/bin/env bash
#SBATCH --job-name=ci26_cnn_lm
#SBATCH --output=/home/hoongte/chaoyang/others/hackthon/logs/ci26_cnn_long_main_%j.out
#SBATCH --error=/home/hoongte/chaoyang/others/hackthon/logs/ci26_cnn_long_main_%j.err
#SBATCH --account=ai
#SBATCH --partition=gpu
#SBATCH --qos=gpushort
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=02:00:00

set -euo pipefail

# Long-training "main" run.
# Strategy: extend sweep2_2 (the best stage-2 config: lr=7e-4, wd=0, bs=64,
# seed=42 on the baseline cnn architecture, n_epochs=30, val_score=0.21752)
# to 80 epochs to test whether longer training at the proven hyperparameters
# yields further gains. Trains only on `train.zarr`; val is used solely for
# checkpoint selection and final scoring -- no test/leaderboard usage.

HACK_ROOT="/home/hoongte/chaoyang/others/hackthon"
REPO_DIR="$HACK_ROOT/CI2026-StarterKit"

EXP_NAME="baseline_cnn_long_main_h100"
N_EPOCHS=80
BATCH_SIZE=64
LEARNING_RATE="7e-4"
WEIGHT_DECAY="0.0"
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
NOTES="long_main: extends sweep2_2 to 80 epochs (lr=7e-4, wd=0)" \
python hpc/write_run_meta.py

echo "[info] Completed long run: $EXP_NAME"
