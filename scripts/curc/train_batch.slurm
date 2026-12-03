#!/bin/bash
# Run several dico.train runs one after another inside ONE job (one wait in the queue instead of
# one per run). The plan file has one line of dico.train arguments per run. Usually created by
# scripts/run_encoders.sh; by hand:
#   echo "--model roberta-base --seed 42 --exp E1" > logs/plans/my.txt
#   sbatch --time=00:40:00 scripts/curc/train_batch.slurm logs/plans/my.txt
#SBATCH --job-name=dico_batch
#SBATCH --account=ucb-general
#SBATCH --partition=aa100
#SBATCH --qos=gpu-normal
#SBATCH --gres=gpu:a100-40gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out

set -uo pipefail
PLAN=${1:?usage: sbatch scripts/curc/train_batch.slurm <plan-file>}

module purge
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
n=0; failed=0
while IFS= read -r line || [ -n "$line" ]; do
  [ -z "$line" ] && continue
  n=$((n+1))
  echo "=== run $n: $line"
  # a failing run must not stop the remaining runs
  python -u -m dico.train $line || { echo "FAILED run $n: $line"; failed=$((failed+1)); }
done < "$PLAN"
echo "batch finished: $n runs, $failed failed"
[ "$failed" -eq 0 ]
