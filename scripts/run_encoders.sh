#!/bin/bash
# Submit the encoder runs (R1, Darshil). Run from the repo root on CURC:
#   bash scripts/run_encoders.sh e1 | seeds | e6 | tuned | e3 | e7
# Set DRY=1 to print the commands instead of submitting them.
#   e1      six encoders x seed 42 (default hyperparameters)
#   seeds   the same six encoders x seeds 43, 44 (3-seed mean +- sd for the main table)
#   e6      Optuna sweep (val only, 12 trials) on the two best encoders; set BEST1 / BEST2
#   tuned   BEST1 / BEST2 (or TUNED_MODELS) x seeds 43, 44 with the hyperparameters found by e6 (read from the e6 config.json)
#   e3      consistency loss (LAMBDA, default 0.5) on BEST1 x 3 seeds, tuned hyperparameters.
#           The "off" arm is the e6/tuned runs of the same model.
#   e7      (stretch) learning curve, train_frac 0.25 and 0.5 on BEST1, tuned hyperparameters
#
# Where to run: sbatch options that choose the GPU go in OPTS_BASE / OPTS_LARGE (no --time here), e.g.
#   OPTS_BASE="--partition=artxpro6000 --gres=gpu:rtx_pro_6000_1g.24gb:1" \
#   OPTS_LARGE="--partition=artxpro6000 --gres=gpu:rtx_pro_6000_2g.48gb:1" bash scripts/run_encoders.sh e1
# sbatch options must come BEFORE the script name; everything after it goes to dico.train.
set -euo pipefail
STEP=${1:?usage: run_encoders.sh e1|seeds|e6|tuned|e3|e7}
mkdir -p logs
SUBMIT="sbatch"
SCRIPT="scripts/curc/train_encoder.slurm"
[ "${DRY:-0}" = 1 ] && SUBMIT="echo $SUBMIT"
MODELS="bert-base-uncased roberta-base roberta-large microsoft/deberta-v3-base microsoft/deberta-v3-large answerdotai/ModernBERT-base"
OPTS_BASE="${OPTS_BASE:-}"
OPTS_LARGE="${OPTS_LARGE:-}"
PYBIN="${PYBIN:-/projects/${USER:-me}/software/conda_envs/dico/bin/python}"
[ -x "$PYBIN" ] || PYBIN=python

is_large() { case $1 in *large*) return 0;; *) return 1;; esac; }
# sbatch options for one run of model $1; $2 = base time, $3 = large time (observed: ~2-3 min per run on a slice)
opts() {
  if is_large "$1"; then echo "--time=$3 $OPTS_LARGE"; else echo "--time=$2 $OPTS_BASE"; fi
}
# "--lr .. --epochs .. --batch_size .." chosen by the E6 sweep for model $1 (val-only), else the defaults
hp_for() {
  local short=${1##*/}
  $PYBIN - "$short" <<'PY'
import json, sys
from pathlib import Path
p = Path("results/runs") / f"E6_{sys.argv[1]}_s42" / "config.json"
if p.exists():
    c = json.loads(p.read_text())
    print(f"--lr {c['lr']} --epochs {c['epochs']} --batch_size {c['batch_size']}")
else:
    print(f"WARNING: no E6 config for {sys.argv[1]}; using defaults", file=sys.stderr)
    print("--lr 2e-5 --epochs 5 --batch_size 32")
PY
}

case $STEP in
e1)
  for m in $MODELS; do
    $SUBMIT $(opts $m 00:30:00 00:45:00) $SCRIPT --model $m --seed 42 --exp E1
  done ;;
seeds)
  for m in $MODELS; do for s in 43 44; do
    $SUBMIT $(opts $m 00:30:00 00:45:00) $SCRIPT --model $m --seed $s --exp E1
  done; done ;;
e6)
  for m in "${BEST1:?set BEST1}" "${BEST2:?set BEST2}"; do
    # Optuna: 12 trials x 3-6 epochs, then one retrain with the best parameters
    $SUBMIT $(opts $m 01:00:00 01:30:00) $SCRIPT --model $m --seed 42 --exp E6 --optuna 12
  done ;;
tuned)
  # TUNED_MODELS="a b" restricts the step to models whose E6 sweep has finished (default: BEST1 BEST2)
  for m in ${TUNED_MODELS:-"${BEST1:?set BEST1 or TUNED_MODELS}" "${BEST2:?set BEST2 or TUNED_MODELS}"}; do
    hp=$(hp_for $m)
    for s in 43 44; do
      $SUBMIT $(opts $m 00:30:00 00:45:00) $SCRIPT --model $m --seed $s --exp E6 $hp
    done
  done ;;
e3)
  hp=$(hp_for "${BEST1:?set BEST1}")
  for s in 42 43 44; do
    $SUBMIT $(opts $BEST1 00:30:00 00:45:00) $SCRIPT --model $BEST1 --seed $s --exp E3 $hp --consistency_loss "${LAMBDA:-0.5}"
  done ;;
e7)
  hp=$(hp_for "${BEST1:?set BEST1}")
  # 25% and 50% of the training pairs, 3 seeds each (the seed also picks which pairs); the 100% point is the
  # E6 runs of the same model (same tuned hyperparameters)
  for f in 0.25 0.5; do for s in 42 43 44; do
    $SUBMIT $(opts $BEST1 00:30:00 00:45:00) $SCRIPT --model $BEST1 --seed $s --exp E7 $hp --train_frac $f
  done; done ;;
*) echo "unknown step $STEP"; exit 1 ;;
esac
