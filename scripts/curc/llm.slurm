#!/bin/bash
# E4: one Qwen2.5 run on CURC Alpine (C2, Tanay). Submit from the repo root. All arguments go
# straight to dico.llm_lora:
#   sbatch scripts/curc/llm.slurm --mode lora --model Qwen/Qwen2.5-1.5B --seed 42
#   sbatch scripts/curc/llm.slurm --mode lora --model Qwen/Qwen2.5-7B --seed 42 --grad_checkpointing
#   sbatch scripts/curc/llm.slurm --mode prompt --model Qwen/Qwen2.5-7B-Instruct --shots 4
# Quick test (1 h max):
#   sbatch --partition=atesting_a100 --qos=gpu-testing --gres=gpu:1 --time=00:30:00 scripts/curc/llm.slurm \
#     --mode lora --epochs 1 --val_only
# IMPORTANT: run `mkdir -p logs` once before the first sbatch; SLURM opens the log file before this script runs.
#SBATCH --job-name=dico_llm
#SBATCH --account=ucb-general
#SBATCH --partition=aa100
#SBATCH --qos=gpu-normal
#SBATCH --gres=gpu:a100-40gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail

module purge
module load miniforge 2>/dev/null || module load anaconda
export CONDA_ENVS_PATH=/projects/$USER/software/conda_envs
conda activate dico

export HF_HOME=/scratch/alpine/$USER/hf_cache
export TOKENIZERS_PARALLELISM=false
cd "$SLURM_SUBMIT_DIR"

nvidia-smi
python -u -m dico.llm_lora "$@"
