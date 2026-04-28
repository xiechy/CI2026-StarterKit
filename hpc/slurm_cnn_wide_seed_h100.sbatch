#!/usr/bin/env bash
#SBATCH --job-name=ci26_cnn_w
#SBATCH --output=/home/hoongte/chaoyang/others/hackthon/logs/ci26_cnn_wide_%A_%a.out
#SBATCH --error=/home/hoongte/chaoyang/others/hackthon/logs/ci26_cnn_wide_%A_%a.err
#SBATCH --account=ai
#SBATCH --partition=gpu
#SBATCH --qos=gpumedium
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --array=0-3

set -euo pipefail

# Wide arch ensemble: cnn_v2 architecture (hidden=192, n_blocks=6) but
# trained with the proven long_main hyperparameters (lr=7e-4, wd=0,
# bs=64, 80 epochs, threshold=0.99, NO scheduler). The previous
# baseline_cnn_v2_h100 (lr=8e-4, wd=1e-5, cosine, threshold=0.995) was
# bad (0.211); we want to know if the wider arch is bad or whether it
# was the hyperparameters. 4 seeds for ensemble diversity.

HACK_ROOT="/home/hoongte/chaoyang/others/hackthon"
REPO_DIR="$HACK_ROOT/CI2026-StarterKit"
IDX="${SLURM_ARRAY_TASK_ID}"

SEEDS=(42 0 1 7)
SEED="${SEEDS[$IDX]}"

EXP_NAME="cnn_wide_seed${SEED}_h100"
N_EPOCHS=80
BATCH_SIZE=64
LEARNING_RATE="7e-4"
WEIGHT_DECAY="0.0"
BEST_THRESHOLD="0.99"
HIDDEN_DIM=192
N_BLOCKS=6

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

echo "[info] Wide arch run: idx=$IDX seed=$SEED exp_name=$EXP_NAME hidden=$HIDDEN_DIM n_blocks=$N_BLOCKS"

# Use baseline_cnn experiment so we get the "no scheduler, threshold=0.99,
# wd=0" model config, then override the network architecture via CLI.
python scripts/train.py \
  +experiments=baseline_cnn \
  exp_name="$EXP_NAME" \
  device=cuda \
  n_epochs="$N_EPOCHS" \
  batch_size="$BATCH_SIZE" \
  learning_rate="$LEARNING_RATE" \
  model.weight_decay="$WEIGHT_DECAY" \
  model.best_threshold="$BEST_THRESHOLD" \
  network.hidden_dim="$HIDDEN_DIM" \
  network.n_blocks="$N_BLOCKS" \
  seed="$SEED"

python scripts/forecast.py \
  +experiments=baseline_cnn \
  exp_name="$EXP_NAME" \
  device=cuda \
  network.hidden_dim="$HIDDEN_DIM" \
  network.n_blocks="$N_BLOCKS" \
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
HIDDEN_DIM="$HIDDEN_DIM" \
N_LAYERS="$N_BLOCKS" \
NOTES="cnn_wide seed=$SEED: hidden=192 n_blocks=6, long_main hyperparams" \
python hpc/write_run_meta.py

echo "[info] Completed cnn_wide run: $EXP_NAME"
