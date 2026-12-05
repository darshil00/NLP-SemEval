# Reproducing the encoder results (Track 1, English)

Code lives in `dico/`; the organizers' `starter_kit/` and `evaluation_functions/` are reference only.
Every reported number is a line in `results/log/<name>.jsonl`, written by `dico.evaluate` with the
official scorer. Tables are generated from those logs, never typed by hand.

## Setup
```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt          # transformers>=4.56,<5
pytest                                      # all tests run offline on tiny models
```
CURC Alpine: see `scripts/curc/README.md`, then `bash scripts/curc/setup_env.sh` and
`bash scripts/curc/download_models.sh`.

## Rules the code enforces
- Training uses only the grouped train part (`dico.data.grouped_split`, seed 42, grouped by `pair_id`).
- The best epoch and all hyperparameters are chosen on the grouped val part. Dev is predicted once,
  after the model is fixed.
- No PhrasIS data; no use of "pair has no partner" as a signal.

## One encoder run (E1)
```bash
python -m dico.train --model microsoft/deberta-v3-base --seed 42 --exp E1
```
Writes `results/runs/<exp_id>/{val_probs.npy, dev_probs.npy, dev.csv, config.json}` and one log line.
Other experiments:
```bash
python -m dico.train --model roberta-base --seed 42 --exp E3 --consistency_loss 0.5   # E3
python -m dico.train --model roberta-base --seed 42 --exp E6 --optuna 12              # E6 sweep (val only)
python -m dico.train --model roberta-base --seed 42 --exp E7 --train_frac 0.5         # E7 learning curve
python -m dico.predict --ckpt results/runs/<exp_id>/model --out results/runs/<exp_id> # needs --save_model
```

## On CURC (the exact sequence behind the paper's encoder results)
Pick the GPU with `OPTS_BASE` / `OPTS_LARGE` (partition and GRES only; time limits are set per step).
Whole GPUs were busy during our runs, so we used MIG slices of the `artxpro6000` partition:
```bash
export OPTS_BASE="--partition=artxpro6000 --gres=gpu:rtx_pro_6000_1g.24gb:1"
export OPTS_LARGE="--partition=artxpro6000 --gres=gpu:rtx_pro_6000_2g.48gb:1"
```
Check what is free with `sinfo -p <partition> -O "partition,statecompact,nodes,gres:40,gresused:50"`.
Then, in this order:
```bash
bash scripts/run_encoders.sh e1       # E1: six encoders, seed 42 (default hyperparameters)
bash scripts/run_encoders.sh seeds    # E1: the same six encoders, seeds 43 and 44
python -m dico.pick_best --exp E1 --seed 42 --top 2    # best two by VALIDATION F1 (never dev); prints export BEST1=... BEST2=...
bash scripts/run_encoders.sh e6       # E6: Optuna (12 trials) for BEST1 and BEST2, then a seed-42 retrain
bash scripts/run_encoders.sh tuned    # E6: BEST1 and BEST2, seeds 43 and 44, with the settings E6 found (read from its config.json)
bash scripts/run_encoders.sh e3       # E3: consistency loss (LAMBDA, default 0.5) on BEST1, seeds 42-44; the off arm is the E6 runs
bash scripts/run_encoders.sh e7       # E7: learning curve on BEST1 with 25% and 50% of the training pairs, seeds 42-44; the 100% point is the E6 runs
```
`DRY=1` prints the sbatch commands without submitting. `TUNED_MODELS="a b"` limits the `tuned` step to models whose E6 sweep is done.
Each run takes one to three minutes on a slice. roberta-large at lr 2e-5 is unstable (one of three seeds collapsed);
`E1b` (roberta-large, lr 1e-5) is the documented variant. Seeds are never dropped because of a dev score.
`E1b` was launched by hand (it has no step in the script): `sbatch --time=00:45:00 $OPTS_LARGE scripts/curc/train_encoder.slurm --model roberta-large --seed 42 --exp E1b --lr 1e-5`, for seeds 42, 43 and 44.
Results are appended to `results/log/darshil.jsonl` (the log of the team member who ran them) on the cluster; copy that file and `results/runs/` back with `scp`.

## Joint decoding, ensembling, tables
`python -m dico.decode --run results/runs/<exp_id>`; `dico/ensemble.py`; `dico/analysis/make_tables.py`
(see the README for the run-output contract and the commands).

## Fresh-clone check
A fresh clone of this repository with the environment above passes the test suite. It also reproduces the logged dev scores of the final system with the official scorer, and rebuilds the final ensemble's `dev.csv` byte for byte from the committed member probabilities. The commands are in the README, under "Verify the results".
