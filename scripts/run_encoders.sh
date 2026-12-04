#!/bin/bash
# Submit the encoder runs (R1, Darshil). Run from the repo root on CURC:
#   bash scripts/run_encoders.sh e1 | e6 | final | e3 | e7
# Set DRY=1 to print the commands instead of submitting them.
#   e1     six encoders x 1 seed (default hyperparameters)
#   e6     Optuna sweep (val only) on the two best encoders; set BEST1 / BEST2
#   final  best two encoders x 3 seeds with the tuned hyperparameters; one batch job per model (LR/EPOCHS/BS)
#   e3     consistency loss ON x 3 seeds on the best encoder (off arm = final runs); BEST1, LAMBDA
#   e7     (stretch) learning curve, train_frac 0.25/0.5 on the best encoder
set -euo pipefail
STEP=${1:?usage: run_encoders.sh e1|e6|final|e3|e7}
mkdir -p logs
SUBMIT="sbatch scripts/curc/train_encoder.slurm"
BATCH="sbatch"
[ "${DRY:-0}" = 1 ] && SUBMIT="echo $SUBMIT" && BATCH="echo $BATCH"
mkdir -p logs/plans
# fresh plan file for a batch job (one dico.train argument line per run); prints its path
plan_file() { local f="logs/plans/$(echo "$1" | tr '/' '_').txt"; : > "$f"; echo "$f"; }
# --time for a batch of N runs of model $1: ~10 min per base run, ~30 min per large run, +10 min
batch_time() {
  local per=10; case $1 in *large*) per=30;; esac
  local t=$(( $2 * per + 10 ))
  printf -- "--time=%d:%02d:00" $((t/60)) $((t%60))
}
MODELS="bert-base-uncased roberta-base roberta-large microsoft/deberta-v3-base microsoft/deberta-v3-large answerdotai/ModernBERT-base"
SEEDS="42 43 44"
HP="--lr ${LR:-2e-5} --epochs ${EPOCHS:-5} --batch_size ${BS:-32}"
# Short time limits start sooner (backfill). Estimates on one A100: base ~3-10 min, large ~10-30 min
# per run (5 epochs). Adjust after checking `sacct` Elapsed of the E1 runs.
LARGE_TIME="--time=01:00:00"
E6_TIME="--time=${E6_HOURS:-2}:00:00"   # Optuna: 12 trials x 3-6 epochs, a few runs in one job

case $STEP in
e1)
  for m in $MODELS; do
    t=""; case $m in *large*) t=$LARGE_TIME;; esac
    $SUBMIT $t --model $m --seed 42 --exp E1
  done ;;
e6)
  for m in "${BEST1:?set BEST1}" "${BEST2:?set BEST2}"; do
    $SUBMIT $E6_TIME --model $m --seed 42 --exp E6 --optuna 12
  done ;;
final)
  # one job per model, all 3 seeds inside it
  for m in "${BEST1:?set BEST1}" "${BEST2:?set BEST2}"; do
    plan=$(plan_file "final_$m")
    for sd in $SEEDS; do echo "--model $m --seed $sd --exp E1 $HP" >> "$plan"; done
    $BATCH $(batch_time "$m" 3) scripts/curc/train_batch.slurm "$plan"
  done ;;
e3)
  # E3 "off" arm = the final E1 runs of BEST1 (same hyperparameters, lambda 0), so only the "on"
  # arm is trained here: 3 seeds in one job.
  plan=$(plan_file "e3_${BEST1:?set BEST1}")
  for sd in $SEEDS; do
    echo "--model $BEST1 --seed $sd --exp E3 $HP --consistency_loss ${LAMBDA:-0.5}" >> "$plan"
  done
  $BATCH $(batch_time "$BEST1" 3) scripts/curc/train_batch.slurm "$plan" ;;
e7)
  for f in 0.25 0.5; do
    $SUBMIT $LARGE_TIME --model "${BEST1:?set BEST1}" --seed 42 --exp E7 $HP --train_frac $f
  done ;;
*) echo "unknown step $STEP"; exit 1 ;;
esac
