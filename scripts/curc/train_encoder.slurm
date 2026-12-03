#!/bin/bash
# C1 (Darshil): one encoder fine-tuning run on CURC Alpine. Submit from the repo root. All
# arguments go straight to dico.train:
#   sbatch scripts/curc/train_encoder.slurm --model microsoft/deberta-v3-base --seed 42 --exp E1
#   sbatch scripts/curc/train_encoder.slurm --model roberta-base --seed 42 --exp E3 --consistency_loss 0.5
#   sbatch scripts/curc/train_encoder.slurm --model roberta-base --seed 42 --exp E6 --optuna 12
# Quick test (1 h max):
#   sbatch --partition=atesting_a100 --qos=gpu-testing --gres=gpu:1 --time=00:30:00 \
#     scripts/curc/train_encoder.slurm --model bert-base-uncased --epochs 1 --exp test --no_log
# IMPORTANT: run `mkdir -p logs` once before the first sbatch; SLURM opens the log file before this script runs.
#SBATCH --job-name=dico_enc
#SBATCH --account=ucb-general
#SBATCH --partition=aa100
#SBATCH --qos=gpu-normal
#SBATCH --gres=gpu:a100-40gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00   # base encoders take ~3-10 min; short requests start sooner (backfill). Override with --time=
#SBATCH --output=logs/%x_%j.out

set -euo pipefail

module purge
# `module load miniforge` failed intermittently when many jobs started at once (the old
# `|| module load anaconda` fallback does not exist on Alpine), so retry and show the real error.
for i in 1 2 3 4 5; do
  module load miniforge && break
  echo "module load miniforge failed (attempt $i), retrying in 15 s" >&2
  sleep 15
done
command -v conda >/dev/null || { echo "conda not available after retries" >&2; exit 1; }
export CONDA_ENVS_PATH=/projects/$USER/software/conda_envs
conda activate dico

export HF_HOME=/scratch/alpine/$USER/hf_cache
export TOKENIZERS_PARALLELISM=false
cd "$SLURM_SUBMIT_DIR"

nvidia-smi
python -u -m dico.train "$@"
