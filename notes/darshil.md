# Lab notebook: Darshil

Append one entry per experiment or decision, newest at the bottom. The paper is written from these notes.

Template:
### YYYY-MM-DD: <task ID> <short title>
- **What / why:**
- **Command / config:** (script, model, seed, branch@commit)
- **Result:** (log line in `results/log/darshil.jsonl`)
- **Observations / surprises:**
- **External resources used:** (models, datasets; must be disclosed in the paper)

### 2026-12-02: C1 encoder pipeline (code only, no experiments yet)
- **What / why:** `dico/train.py` (cross-encoder fine-tuning, per-epoch val weighted-F1 model selection, `--consistency_loss`, `--optuna`, `--train_frac`), `dico/predict.py` (checkpoint -> contract files), `scripts/curc/train_encoder.slurm`, `scripts/run_encoders.sh`, `tests/test_train.py`.
- **Design choices:** dev is predicted once after the best-val epoch is restored, never used for selection. Paired batching only when lambda > 0 (pairs are units, unpaired rows get CE only; "no partner" is never used as a signal). Loss = [sum CE + lambda * sum symKL over pairs] / n_rows. Optuna: TPE over lr 1e-5..5e-5 (log), epochs 3..6, batch {16,32}, objective = best-epoch val F1w; then retrains with the best params.
- **Command / config:** local CPU smoke only (tiny offline BERT in tests; `google/bert_uncased_L-2_H-128_A-2`, 64 rows). Branch c1/encoder-pipeline.
- **Result:** no dev score logged yet (needs CURC runs, R1). 7 train tests pass; full suite ok except 6 `tests/test_llm.py` failures on Windows (WinError 123: the model path is embedded in the run-folder name), not C1 code.
- **External resources used (to disclose):** planned encoders BERT-base (bert-base-uncased), RoBERTa-base/large, DeBERTa-v3-base/large (microsoft), ModernBERT-base (answerdotai); tiny test models google/bert_uncased_L-2_H-128_A-2 (smoke only, not in results).

### 2026-12-02: C1 follow-up (CURC prep)
- **What / why:** added `scripts/curc/download_models.sh` (pre-fetch the six encoders to `/scratch/alpine/$USER/hf_cache` on a login/compile node) and `REPRODUCE.md` (draft for D5.1). C1 merged as #8; the `llm_lora` Windows path fix went in with it.
- **Observations:** tests need transformers 4.57.x (`<5` pin); under 5.x the tiny-Qwen tokenizer test fixture breaks.

### 2026-12-02: D5.1 draft sections
- **What / why:** drafted `paper/sections/system.tex` and `paper/sections/setup.tex` from the code while waiting for CURC. No numbers; TODO markers for the LLM paragraph (Tanay), the decoding paragraph (Aditya), lambda, compute hours and the E7 paragraph.

### 2026-12-03: E1 first submission failed (all six jobs, 3-7 s)
- **What happened:** smoke test (job 36739036, bert-base, 1 epoch) ran on cuda in 2m38s. The six E1 jobs (36739083-88) died at startup: `module load miniforge` failed, the `|| module load anaconda` fallback is unknown on Alpine, `set -e` stopped the job. Intermittent, since the same line worked for the smoke test.
- **Fix:** retry loop around `module load miniforge` in `scripts/curc/train_encoder.slurm`. `llm.slurm` and `starter_kit_track1.slurm` use the same pattern (Tanay/Aditya may want the same fix).

### 2026-12-03: tighter SLURM time limits
- E1 jobs were waiting on QOSGrpGRES; requested limits cut from 1.5 h / 3 h to 30 min (base) / 1 h (large) so the scheduler can backfill them. E6 gets `E6_HOURS` (default 2 h). Re-check against `sacct` Elapsed once E1 finishes.

### 2026-12-03: batched launcher for E6 / final / E3
- **What / why:** GPU jobs wait on the QOSGrpGRES cap, so each separate job costs a queue wait. Added `scripts/curc/train_batch.slurm` (runs the lines of a plan file one after another in one job, a failing run does not stop the rest), `dico/pick_best.py` (best encoders by validation F1 only), and `run_encoders.sh final|e3` now submit one batch job per model (3 seeds each).
- **Design note for the analysis:** the E3 "off" arm is the final E1 runs of the best encoder (same hyperparameters, lambda 0), so only the "on" arm (3 seeds) is trained under exp E3. make_tables needs to pair E3 with those E1 runs.
