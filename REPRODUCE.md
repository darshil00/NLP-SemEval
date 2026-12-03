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
CURC Alpine: see `notes/cluster_howto.md`, then `bash scripts/curc/setup_env.sh` and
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

## On CURC
```bash
bash scripts/run_encoders.sh e1                                    # six encoders x 1 seed
BEST1=... BEST2=... bash scripts/run_encoders.sh e6                # Optuna, best two
BEST1=... BEST2=... LR=... EPOCHS=... BS=... bash scripts/run_encoders.sh final   # x 3 seeds
BEST1=... LAMBDA=0.5 bash scripts/run_encoders.sh e3               # consistency loss on/off
```
`DRY=1` prints the sbatch commands without submitting.

## Joint decoding, ensembling, tables
`python -m dico.decode --run results/runs/<exp_id>`; `dico/ensemble.py`; `dico/analysis/make_tables.py`
(see `PLAN.md` for the run-output contract).

## Fresh-clone check
_To be completed after the results freeze (D5.1): clone, install, run one config, compare to the log._
