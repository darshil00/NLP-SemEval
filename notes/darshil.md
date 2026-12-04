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

### 2026-12-04: CURC GPU queue estimates (no Colab)
- **Why:** `sbatch --test-only` for a 30 min, 1-GPU job estimated starts of aa100 Dec 6 10:44, artxpro6000 Dec 6 15:36 (1g.24gb slice) / 17:37 (full GPU), ah200 Dec 9-10, al40 Dec 20; the A100 MIG slice request failed ("allocation failure"). gh200 (ARM) and ami100 (AMD) cannot run our x86 CUDA environment. We stay on CURC; looking at the partitions' free GPUs (`sinfo ... gresused`) to choose where to submit.
- **Code:** added `dico/pick_best.py` (best encoders by VALIDATION F1) with a test; `train.py` enables bf16 autocast only on compute capability >= 8.

### 2026-12-04: E1 submitted on artxpro6000 MIG slices
- **Why there:** `sinfo -O ...gresused` showed free slices only on artxpro6000 (24 of 32 `1g.24gb`, 9 of 16 `2g.48gb`); every whole A100/H200/RTX 6000 was in use. `sbatch --test-only` had estimated Dec 6 for these, but jobs started within seconds, so the estimate is a conservative upper bound.
- **Limits:** `sacctmgr show qos gpu-normal`: per-user caps 7 x `rtx_pro_6000_1g.24gb`, 4 x `rtx_pro_6000_2g.48gb`, 3 x `a100_80gb`, 3 x `l40`, 4 x `h200`, 6 x `a100-40gb`; group caps are higher, which explains the earlier `QOSGrpGRES` waits on aa100.
- **Command:** `OPTS_BASE="--partition=artxpro6000 --gres=gpu:rtx_pro_6000_1g.24gb:1 --time=01:00:00" OPTS_LARGE="--partition=artxpro6000 --gres=gpu:rtx_pro_6000_2g.48gb:1 --time=01:30:00" bash scripts/run_encoders.sh e1` (jobs 36833586-91: bert-base, roberta-base, roberta-large, deberta-v3-base, deberta-v3-large, ModernBERT-base).
- **Compute to disclose:** CURC Alpine, NVIDIA RTX PRO 6000 Blackwell MIG slices (1g.24gb for base models, 2g.48gb for large models).

### 2026-12-04: E1 results (seed 42) and the next stages
- **Runs:** jobs 36833586-91 all COMPLETED in 1m39s-2m43s each on the MIG slices (far faster than the 10-50 min I had estimated), so the dropped items fit again: E6 Optuna, 3 seeds for everything, E3.
- **E1 dev scores (F1w / SoftCons / HardCons), seed 42, default hyperparameters (lr 2e-5, 5 epochs, bs 32):** bert-base .614/.765/.635, roberta-base .717/.812/.715, roberta-large .700/.820/.722, deberta-v3-base .799/.870/.801, deberta-v3-large .834/.852/.823, ModernBERT-base .637/.733/.621. (Reference only: the best two are chosen by VALIDATION F1 with `dico.pick_best`, not by these.)
- **Launcher:** `run_encoders.sh` rewritten: steps e1, seeds (all six x seeds 43/44), e6 (best two), tuned (best two x seeds 43/44 with the E6 hyperparameters read from the E6 config.json), e3, e7; every step honors OPTS_BASE/OPTS_LARGE (partition and GRES only, time is set per step).
- **Plan:** E3 off arm = the E6/tuned runs of the same model; E3 on arm (lambda 0.5) trained with the same tuned hyperparameters.

### 2026-12-04: roberta-large instability and rules for failed runs
- **Finding:** roberta-large at the default lr 2e-5 is unstable across seeds (dev F1w .700 / .135 (seed 43, collapsed) / .381): mean .405 +- .284. deberta-v3-large Optuna trial 4 also collapsed (val F1w .1465 at lr 1.6e-5, bs 16, 5 epochs). Reported as is, not dropped.
- **Documented variant:** `E1b` = roberta-large at lr 1e-5, seeds 42-44 (jobs 36834542-44). The lr was chosen from the observed instability, not from dev scores.
- **Rule for the remaining runs (fixed before E6 finished):** a run with val F1w < 0.5 counts as diverged and is rerun once with the next unused seed; the diverged run stays in the log and the paper reports the number of restarts. A run is never replaced because of its dev score.

### 2026-12-04: setup.tex updated
- Filled in what is known (Optuna 12 trials, base-model tuned settings, lambda 0.5, seeds, roberta-large instability, restart rule). Compute paragraph corrected: the runs used RTX PRO 6000 MIG slices, not A100. Remaining TODOs: large model's tuned settings (E6 large config.json), number of restarts actually needed, GPU-hours (sacct), E7 paragraph only if run.

### 2026-12-04: E3 and tuned seeds finished (R1 core done)
- **E3 vs off arm (deberta-v3-large, same tuned hyperparameters, dev, 3 seeds):** off (E6) Acc .818+-.006 / F1w .818+-.006 / Soft .865+-.022 / Hard .819+-.016; on (lambda 0.5) Acc .827+-.013 / F1w .827+-.014 / Soft .882+-.006 / Hard .833+-.006. Differences (+.009 / +.017 / +.014) are about the size of the sds, so not conclusive at 3 seeds. On validation there is no gain (mean val F1w .811 on vs .815 off).
- **E6 deberta-v3-base tuned (3 seeds):** Acc .822+-.007, F1w .824+-.007, Soft .878+-.008, Hard .828+-.010. E6 deberta-v3-large tuned (3 seeds): Acc .818+-.006, F1w .818+-.006.
- **Restart rule:** no run had val F1w < 0.5 (lowest best-val among tuned and E3 runs: .802), so no restarts. E7 not run.

### 2026-12-04: E7 learning curve (decided before running)
- **Why now:** E7 was a stretch item that I had proposed skipping while GPU time looked scarce; runs turned out to take 1-2 min on a slice (all 30 runs + both Optuna sweeps = 0.98 slice-hours), so it is cheap.
- **Design (fixed in advance):** deberta-v3-large with the E6-tuned settings (lr 1.54e-5, 6 epochs, batch 32, lambda 0), 25% and 50% of the training pairs (whole pairs, sampled from the grouped train part), seeds 42/43/44 each (the seed also picks the subset) = 6 runs; the 100% point is the E6 deberta-v3-large runs.
- **Reporting rule:** all six runs are reported, whatever they show; no seed or fraction is dropped or rerun because of a dev score. The same restart rule applies (val F1w < 0.5 counts as diverged, rerun once with the next seed, the diverged run stays in the log).
- **Command:** `bash scripts/run_encoders.sh e7` with BEST1=microsoft/deberta-v3-large and OPTS_LARGE for the artxpro6000 2g.48gb slice.
- **Result (dev, deberta-v3-large, tuned, mean ± sd over seeds 42-44):** 25%: F1w 0.600 ± 0.069, SoftCons 0.801 ± 0.052, HardCons 0.656 ± 0.056; 50%: 0.742 ± 0.023, 0.833 ± 0.051, 0.752 ± 0.049; 100% (E6): 0.818 ± 0.006, 0.865 ± 0.022, 0.819 ± 0.016. All six runs reported, no restarts (the 25% seed-42 run scored 0.526 on dev; restart rule is on val F1w < 0.5 and was not triggered). Note: the first E7 submission used a stale CURC checkout (r1/pick-best, seed 42 only); seeds 43/44 were submitted by hand with the identical settings.
- **Reading:** F1w keeps rising with data and has not flattened at 100% (+0.14 from 25% to 50%, +0.08 from 50% to 100%); variance is large at 25% because the seed also picks the subset. More pairs would likely help; no claim beyond the three points.
