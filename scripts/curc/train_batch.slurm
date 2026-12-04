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
