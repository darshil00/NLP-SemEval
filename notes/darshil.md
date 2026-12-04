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

### 2026-12-04: E1 failed again (jobs 36762490-95, ~80 s)
- **What happened:** the retry loop from 12-03 did not help: `module load miniforge` was "unknown" on the compute nodes these jobs landed on, every attempt, then `conda not available after retries`. The smoke test had landed on a node that has the module. So the module is missing on some aa100 nodes, not intermittent.
- **Fix:** `train_encoder.slurm` tries the module once, otherwise puts `/projects/$USER/software/conda_envs/dico/bin` on PATH and uses that python; it prints torch/transformers versions first so an env problem fails fast. Same change on the batch launcher.

### 2026-12-04: run_encoders.sh option-order bug + per-size partition options
- **Bug:** `run_encoders.sh` put `--time=...` AFTER the script name (`sbatch scripts/curc/train_encoder.slurm --time=... --model ...`). Slurm passes everything after the script name to the script, so `--time` would reach `dico.train` as an unrecognized argument and kill every large-model / E6 / final / E3 / E7 job. It went unnoticed because the E1 jobs died earlier on the module problem. Fixed: sbatch options now precede the script path.
- **New:** `OPTS_BASE` / `OPTS_LARGE` env vars add sbatch options (e.g. `--partition=al40 --gres=gpu:l40:1`) per model size, so base and large models can go to different GPU partitions.

### 2026-12-04: CURC GPU queue too long -> Colab for R1
- **Why:** `sbatch --test-only` estimated starts: aa100 Dec 6 10:44, artxpro6000 Dec 6 15:36 (1g.24gb slice) / 17:37 (full), ah200 Dec 9-10, al40 Dec 20; the A100 MIG slice request failed ("allocation failure"). Deadline is Dec 7, so CURC cannot deliver. gh200 (ARM) and ami100 (AMD) are not usable with our x86 CUDA environment.
- **What:** `notebooks/colab_encoders.ipynb` runs the same `dico.train`: E1 six encoders (seed 42), best two by VALIDATION F1 (`dico.pick_best`), seeds 43/44 for them, E3 (lambda 0.5) on the best encoder x 3 seeds. E6 (Optuna) dropped for time. lr is fixed by convention (2e-5 base, 1e-5 large), not tuned on dev.
- **Disclosure for the paper:** encoder runs executed on Google Colab (T4) instead of CURC; same code and scorer. `train.py` now enables bf16 only on compute capability >= 8 (T4 would emulate it slowly).
