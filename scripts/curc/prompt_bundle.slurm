#!/bin/bash
#SBATCH --job-name=dico_prompt
#SBATCH --account=ucb-general
#SBATCH --partition=aa100
#SBATCH --qos=gpu-normal
#SBATCH --gres=gpu:a100-40gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
export HF_HOME=/projects/$USER/hf_cache TOKENIZERS_PARALLELISM=false
PY=${PY:-/projects/$USER/software/conda_envs/dico/bin/python}
cd "$SLURM_SUBMIT_DIR"
SIZE=$1
M=Qwen/Qwen2.5-$SIZE-Instruct
m=qwen2.5-$(echo $SIZE | tr A-Z a-z)-instruct
R=results/runs
run() {
  local out=$R/$1; shift
  if [ -f "$out/config.json" ]; then echo "SKIP $out"; return; fi
  echo "START $out"
  "$PY" -u -m dico.llm_lora --mode prompt --model $M --eval_batch_size 16 "$@" --out "$out" || echo "FAILED $out"
}
run smoke_prompt_$SIZE --shots 4 --val_only
test -f $R/smoke_prompt_$SIZE/config.json
for v in names_defs names_nodefs letters_defs letters_nodefs; do
  for k in 0 4 8; do
    for s in 42 43 44; do
      if [ $k = 0 ] && [ $s != 42 ]; then continue; fi
      run E4_$m-prompt-$v-k${k}_s$s --shots $k --prompt_variant $v --seed $s
    done
  done
done
echo BUNDLE FINISHED
