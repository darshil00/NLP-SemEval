#!/bin/bash
# One-time environment setup on CURC Alpine. Run on a compile node, NOT a login node:
#   ssh <identikey>@login.rc.colorado.edu
#   acompile                      # interactive compile node
#   cd /projects/$USER && git clone https://github.com/darshil00/NLP-SemEval.git
#   bash NLP-SemEval/scripts/curc/setup_env.sh
set -euo pipefail

module purge
module load miniforge 2>/dev/null || module load anaconda   # Alpine provides miniforge (older docs: anaconda)

# Keep envs/caches out of $HOME (small quota)
export CONDA_ENVS_PATH=/projects/$USER/software/conda_envs
export CONDA_PKGS_DIRS=/projects/$USER/software/conda_pkgs
mkdir -p "$CONDA_ENVS_PATH" "$CONDA_PKGS_DIRS" /scratch/alpine/$USER/hf_cache

conda create -y -n dico python=3.11
conda activate dico
pip install --upgrade pip
pip install -r "$(dirname "$0")/../../requirements.txt"

python -c "import torch, transformers; print('torch', torch.__version__, 'cuda build', torch.version.cuda, '| transformers', transformers.__version__)"
echo "Done. Env: $CONDA_ENVS_PATH/dico"
