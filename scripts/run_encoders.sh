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
# sbatch options must come BEFORE the script name; everything after it goes to dico.train
SUBMIT="sbatch"
SCRIPT="scripts/curc/train_encoder.slurm"
[ "${DRY:-0}" = 1 ] && SUBMIT="echo $SUBMIT"
MODELS="bert-base-uncased roberta-base roberta-large microsoft/deberta-v3-base microsoft/deberta-v3-large answerdotai/ModernBERT-base"
SEEDS="42 43 44"
HP="--lr ${LR:-2e-5} --epochs ${EPOCHS:-5} --batch_size ${BS:-32}"
# Short time limits start sooner (backfill). Estimates on one A100: base ~3-10 min, large ~10-30 min
# per run (5 epochs). Adjust after checking `sacct` Elapsed of the E1 runs.
LARGE_TIME="--time=01:00:00"
# Extra sbatch options per model size, to send base and large models to different GPU partitions, e.g.
#   OPTS_BASE="--partition=al40 --gres=gpu:l40:1" OPTS_LARGE="--partition=ah200 --gres=gpu:h200:1" #     bash scripts/run_encoders.sh e1
OPTS_BASE="${OPTS_BASE:-}"
OPTS_LARGE="${OPTS_LARGE:-}"
E6_TIME="--time=${E6_HOURS:-2}:00:00"   # Optuna: 12 trials x 3-6 epochs, a few runs in one job

case $STEP in
e1)
  for m in $MODELS; do
    t="$OPTS_BASE"; case $m in *large*) t="$LARGE_TIME $OPTS_LARGE";; esac
    $SUBMIT $t $SCRIPT --model $m --seed 42 --exp E1
  done ;;
e6)
  for m in "${BEST1:?set BEST1}" "${BEST2:?set BEST2}"; do
    $SUBMIT $E6_TIME $SCRIPT --model $m --seed 42 --exp E6 --optuna 12
  done ;;
final)
  for m in "${BEST1:?set BEST1}" "${BEST2:?set BEST2}"; do
    for s in $SEEDS; do $SUBMIT $LARGE_TIME $SCRIPT --model $m --seed $s --exp E1 $HP; done
  done ;;
e3)
  for s in $SEEDS; do
    $SUBMIT $LARGE_TIME $SCRIPT --model "${BEST1:?set BEST1}" --seed $s --exp E3 $HP --consistency_loss 0
    $SUBMIT $LARGE_TIME $SCRIPT --model "$BEST1" --seed $s --exp E3 $HP --consistency_loss "${LAMBDA:-0.5}"
  done ;;
e7)
  for f in 0.25 0.5; do
    $SUBMIT $LARGE_TIME $SCRIPT --model "${BEST1:?set BEST1}" --seed 42 --exp E7 $HP --train_frac $f
  done ;;
*) echo "unknown step $STEP"; exit 1 ;;
esac
