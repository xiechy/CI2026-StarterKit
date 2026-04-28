#!/usr/bin/env bash
#SBATCH --job-name=ci26_ens_t
#SBATCH --output=/home/hoongte/chaoyang/others/hackthon/logs/ci26_test_ens_%j.out
#SBATCH --error=/home/hoongte/chaoyang/others/hackthon/logs/ci26_test_ens_%j.err
#SBATCH --account=ai
#SBATCH --partition=gpu
#SBATCH --qos=gpushort
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=00:45:00

set -euo pipefail

# For each member of the greedy 6-model ensemble, run forecast.py on the
# *test* suite (4 regions per call) using the trained checkpoint, then
# average the resulting test_*.nc files element-wise into the ensemble
# directory so submit.py can POST them. No evaluation step (no test
# targets are available locally).
#
# Members of the ensemble (architecture, seed):
#   1. cnn_wide_seed1_h100        h=192, n_blocks=6, seed=1
#   2. cnn_wide_seed42_h100       h=192, n_blocks=6, seed=42
#   3. baseline_cnn_long_seed11_h100   h=128, n_blocks=4, seed=11
#   4. baseline_cnn_long_seed2024_h100 h=128, n_blocks=4, seed=2024
#   5. cnn_mid_seed0_h100         h=160, n_blocks=5, seed=0
#   6. cnn_wide_seed7_h100        h=192, n_blocks=6, seed=7
#
# Output: data/forecasts/baseline_cnn_ens_greedy_h100/test_*.nc (4 files)

HACK_ROOT="/home/hoongte/chaoyang/others/hackthon"
REPO_DIR="$HACK_ROOT/CI2026-StarterKit"
ENS_NAME="baseline_cnn_ens_greedy_h100"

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

# member_name hidden_dim n_blocks (3 fields per member, space-separated)
MEMBERS=(
  "cnn_wide_seed1_h100 192 6"
  "cnn_wide_seed42_h100 192 6"
  "baseline_cnn_long_seed11_h100 128 4"
  "baseline_cnn_long_seed2024_h100 128 4"
  "cnn_mid_seed0_h100 160 5"
  "cnn_wide_seed7_h100 192 6"
)

for line in "${MEMBERS[@]}"; do
  read -r MEMBER HIDDEN NBLOCKS <<<"$line"
  echo "[info] === Test forecast: $MEMBER (hidden=$HIDDEN n_blocks=$NBLOCKS) ==="

  if [[ ! -f "data/models/${MEMBER}/best_model.ckpt" ]]; then
    echo "[error] Checkpoint not found: data/models/${MEMBER}/best_model.ckpt" >&2
    exit 1
  fi

  python scripts/forecast.py \
    +experiments=baseline_cnn \
    exp_name="$MEMBER" \
    device=cuda \
    network.hidden_dim="$HIDDEN" \
    network.n_blocks="$NBLOCKS" \
    +suite=test
done

echo "[info] === Averaging test forecasts into $ENS_NAME ==="

python -u hpc/ensemble_eval.py \
  --runs cnn_wide_seed1_h100,cnn_wide_seed42_h100,baseline_cnn_long_seed11_h100,baseline_cnn_long_seed2024_h100,cnn_mid_seed0_h100,cnn_wide_seed7_h100 \
  --output_name "$ENS_NAME" \
  --prefix test \
  --notes "test-side ensemble of greedy 6-member selection (val_score=0.246871)"

echo "[info] === Done. Test forecast files ready at: ==="
ls -la "data/forecasts/$ENS_NAME"/test_*.nc

echo "[info] To submit:"
echo "  python scripts/submit.py exp_name=$ENS_NAME skip_forecast=true email=YOUR_EMAIL"
