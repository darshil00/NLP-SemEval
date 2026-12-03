#!/bin/bash
# Submit the encoder runs (R1, Darshil). Run from the repo root on CURC:
#   bash scripts/run_encoders.sh e1 | e6 | final | e3 | e7
# Set DRY=1 to print the commands instead of submitting them.
#   e1     six encoders x 1 seed (default hyperparameters)
#   e6     Optuna sweep (val only) on the two best encoders; set BEST1 / BEST2
#   final  best two encoders x 3 seeds with the tuned hyperparameters; set LR/EPOCHS/BS per model
#   e3     consistency loss on/off on the best encoder x 3 seeds; set BEST1 (+ LR/EPOCHS/BS)
#   e7     (stretch) learning curve, train_frac 0.25/0.5 on the best encoder
set -euo pipefail
STEP=${1:?usage: run_encoders.sh e1|e6|final|e3|e7}
mkdir -p logs
SUBMIT="sbatch scripts/curc/train_encoder.slurm"
[ "${DRY:-0}" = 1 ] && SUBMIT="echo $SUBMIT"
MODELS="bert-base-uncased roberta-base roberta-large microsoft/deberta-v3-base microsoft/deberta-v3-large answerdotai/ModernBERT-base"
SEEDS="42 43 44"
HP="--lr ${LR:-2e-5} --epochs ${EPOCHS:-5} --batch_size ${BS:-32}"
# large models: smaller lr and longer time limit
LARGE_TIME="--time=03:00:00"

case $STEP in
e1)
  for m in $MODELS; do
    t=""; case $m in *large*) t=$LARGE_TIME;; esac
    $SUBMIT $t --model $m --seed 42 --exp E1
  done ;;
e6)
  for m in "${BEST1:?set BEST1}" "${BEST2:?set BEST2}"; do
    $SUBMIT $LARGE_TIME --model $m --seed 42 --exp E6 --optuna 12
  done ;;
final)
  for m in "${BEST1:?set BEST1}" "${BEST2:?set BEST2}"; do
    for s in $SEEDS; do $SUBMIT $LARGE_TIME --model $m --seed $s --exp E1 $HP; done
  done ;;
e3)
  for s in $SEEDS; do
    $SUBMIT $LARGE_TIME --model "${BEST1:?set BEST1}" --seed $s --exp E3 $HP --consistency_loss 0
    $SUBMIT $LARGE_TIME --model "$BEST1" --seed $s --exp E3 $HP --consistency_loss "${LAMBDA:-0.5}"
  done ;;
e7)
  for f in 0.25 0.5; do
    $SUBMIT $LARGE_TIME --model "${BEST1:?set BEST1}" --seed 42 --exp E7 $HP --train_frac $f
  done ;;
*) echo "unknown step $STEP"; exit 1 ;;
esac
