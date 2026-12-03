#!/bin/bash
# Pre-download the E1 encoders into the shared HF cache (run once on a login/compile node, where
# internet is certain; compute nodes then read the cache). Usage, after setup_env.sh:
#   bash scripts/curc/download_models.sh
set -euo pipefail
module purge
module load miniforge 2>/dev/null || module load anaconda
export CONDA_ENVS_PATH=/projects/$USER/software/conda_envs
conda activate dico
export HF_HOME=/scratch/alpine/$USER/hf_cache
mkdir -p "$HF_HOME"
python - <<'PY'
from huggingface_hub import snapshot_download
for m in ["bert-base-uncased", "roberta-base", "roberta-large", "microsoft/deberta-v3-base",
          "microsoft/deberta-v3-large", "answerdotai/ModernBERT-base"]:
    print("downloading", m, flush=True)
    snapshot_download(m, allow_patterns=["*.json", "*.txt", "*.model", "*.safetensors", "*.bin", "*.py"],
                      ignore_patterns=["*onnx*", "*tf_model*", "*flax*", "*.msgpack", "*.h5"])
print("done")
PY
