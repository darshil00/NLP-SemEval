#!/bin/bash
# Submit the E4 runs (R2, Tanay). Run from the repo root on CURC:
#   bash scripts/run_llm.sh tune | lora | prompt | fewshot
# Set DRY=1 to print the commands instead of submitting them.
#   tune    learning-rate grid on val only (never reads dev); pick lr from config.json
#   lora    final LoRA runs, 2 sizes x 3 seeds (set LR_1_5B / LR_7B from the tune step)
#   prompt  zero-shot: deterministic, so 1 run per setting
#   fewshot k = 4 and 8, 3 seeds (the seed picks the examples)
#   cl      LoRA + consistency loss, fixed LAMBDA (default 0.5, as in the encoder E3), same tuned lr, 3 seeds
#           (on/off ablation: the off arm is the existing lora runs)
set -euo pipefail
STEP=${1:?usage: run_llm.sh tune|lora|prompt|fewshot|cl}
mkdir -p logs
SUBMIT="sbatch scripts/curc/llm.slurm"
[ "${DRY:-0}" = 1 ] && SUBMIT="echo $SUBMIT"
SIZES="1.5B 7B"
VARIANTS="names_defs names_nodefs letters_defs letters_nodefs"

case $STEP in
tune)
  for size in $SIZES; do for lr in 5e-5 1e-4 2e-4; do
    $SUBMIT --mode lora --model Qwen/Qwen2.5-$size --grad_checkpointing --lr $lr --seed 42 --val_only \
      --out results/runs/tune_qwen2.5-$size-lora_lr$lr
  done; done ;;
lora)
  for seed in 42 43 44; do
    $SUBMIT --mode lora --model Qwen/Qwen2.5-1.5B --grad_checkpointing --lr "${LR_1_5B:?set LR_1_5B}" --seed $seed
    $SUBMIT --mode lora --model Qwen/Qwen2.5-7B --grad_checkpointing --lr "${LR_7B:?set LR_7B}" --seed $seed
  done ;;
prompt)
  for size in $SIZES; do for v in $VARIANTS; do
    $SUBMIT --mode prompt --model Qwen/Qwen2.5-$size-Instruct --shots 0 --prompt_variant $v --seed 42
  done; done ;;
fewshot)
  for size in $SIZES; do for v in $VARIANTS; do for k in 4 8; do for seed in 42 43 44; do
    $SUBMIT --mode prompt --model Qwen/Qwen2.5-$size-Instruct --shots $k --prompt_variant $v --seed $seed
  done; done; done; done ;;
cl)
  for seed in 42 43 44; do
    $SUBMIT --mode lora --model Qwen/Qwen2.5-1.5B --grad_checkpointing --lr "${LR_1_5B:?set LR_1_5B}" --seed $seed --consistency_loss "${LAMBDA:-0.5}"
    $SUBMIT --mode lora --model Qwen/Qwen2.5-7B --grad_checkpointing --lr "${LR_7B:?set LR_7B}" --seed $seed --consistency_loss "${LAMBDA:-0.5}"
  done ;;
*) echo "unknown step: $STEP"; exit 1 ;;
esac
