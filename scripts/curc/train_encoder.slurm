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

module purge 2>/dev/null || true
# The miniforge module is missing on some compute nodes ("unknown module"), so fall back to the
# conda env's own python, which does not need the module.
ENV=/projects/$USER/software/conda_envs/dico
if module load miniforge 2>/dev/null && command -v conda >/dev/null; then
  export CONDA_ENVS_PATH=/projects/$USER/software/conda_envs
  conda activate dico
else
  echo "miniforge module unavailable on $(hostname); using $ENV/bin directly"
  export PATH=$ENV/bin:$PATH
fi
python -c "import torch, transformers; print('python', __import__('sys').executable, '| torch', torch.__version__, '| transformers', transformers.__version__)"

export HF_HOME=/scratch/alpine/$USER/hf_cache
export TOKENIZERS_PARALLELISM=false
cd "$SLURM_SUBMIT_DIR"

nvidia-smi
python -u -m dico.train "$@"
