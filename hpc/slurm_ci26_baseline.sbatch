#!/usr/bin/env bash
#SBATCH --job-name=ci26_baseline
#SBATCH --output=/home/hoongte/chaoyang/others/hackthon/logs/ci26_%j.out
#SBATCH --error=/home/hoongte/chaoyang/others/hackthon/logs/ci26_%j.err
#SBATCH --time=24:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1

set -euo pipefail

# Adjust these for your cluster/account.
#SBATCH --account=your_account

export HACK_ROOT="/home/hoongte/chaoyang/others/hackthon"
export REPO_DIR="$HACK_ROOT/CI2026-StarterKit"
export ENV_NAME="ci26_starter_kit"
export EXP_NAME="baseline_mlp_hpc"
export EXPERIMENT="baseline_mlp"
export DEVICE="cuda"
export TEAM_NAME="my_team"

mkdir -p "$HACK_ROOT/logs"
cd "$REPO_DIR"

# First run only (comment out later):
# bash hpc/run_ci26.sh setup_env
# bash hpc/run_ci26.sh download_data

# Train + validation forecasts + local validation score
bash hpc/run_ci26.sh full_val

# Optional submission (requires whitelist email)
# export EMAIL="you@example.com"
# bash hpc/run_ci26.sh submit
