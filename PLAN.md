# DiCo-NLI course project: 6-day plan (due Dec 7)

## Context
This is an NLP course final project. We build a SemEval-2027 Task 2 (DiCo-NLI) style system and write a paper about it. We are not entering the real competition. **Scope: Track 1 (English) only.** The deadline is **2026-12-07** and today is Dec 1, so we have 6 working days. The team is Aditya, Tanay and Darshil, and each of us uses our own Claude Code instance.

The grading rubric covers:
- paper presentation and length
- experiment validity (no leakage, sensible tuning, shared-task rules followed)
- related work
- enough experiments
- results and error analysis
- documented code that reproduces the paper

**No Claude attribution anywhere.** Commits, PRs and the paper must not carry a `Co-Authored-By: Claude` line or any other Claude attribution.

## Where we are now
- The repo holds 3 commits that copied in the **organizers' release**: train and dev data for 4 tracks, the official scorer `evaluation_functions/`, the HF fine-tuning `starter_kit/`, and the proposal LaTeX. We have no code of our own and have run no experiments. torch is not installed. System Python is 3.15, which is too new for the pinned torch; `uv` and Python 3.12 are available.
- The starter kit (`starter_kit/main.py`, `src/trainer/trainer.py`) runs on CUDA or CPU only, has no MPS support, and decodes with plain argmax, so it does nothing for consistency.
- Track 1 data (`final_data/{train,dev}/dico_nli_*_track1_*.csv`):
  - Train: 3042 rows, made of 1282 reversible pairs in both directions plus 478 NEGATIVE_OTHER rows.
  - Labels: 881 BACKWARD / 802 EQUIVALENCE / 881 FORWARD / 478 NEGATIVE_OTHER.
  - Dev: 660 rows (383 pairs).
  - There is no `pair_id` overlap between train and dev.
  - Tracks 2–4 are ES/EU translations of the same pairs. We do not use them.
  - **Artifact:** NEGATIVE_OTHER items have no reversed partner. On dev, "this pair_id has only one row" predicts NEGATIVE_OTHER with 100% accuracy. We must **not exploit this**. We will report it in the paper as a dataset observation, which also earns credit under experiment validity.
- The hidden test set is not released. **Dev becomes our held-out test set.** For tuning and early stopping we split a validation set off train, **grouped by `pair_id`**, so no pair, direction or translation leaks across splits.
- Rules we follow: no PhrasIS, and every external model or dataset is disclosed. Pilot reference numbers (EN): DeBERTa-v3-base reaches F1 .75, SoftCons .84, HardCons .79.

## Core idea for the paper
Directional consistency can be **built into the system**, not only learned.
1. **Joint pair decoding:** pick L to maximize log p(L | A→B) + log p(Rev(L) | B→A). This guarantees consistency for reversible pairs. Items without a partner fall back to argmax.
2. **Direction-aware training:** a symmetric consistency loss (KL between p(A) and the label-permuted p(B)) on paired batches.
3. **Model-family comparison:** encoder-only vs. decoder LLM. This mirrors the pilot paper's comparison of model families.

Each of these becomes an ablation, which gives a clean, analyzable story.

## Experiment matrix (scope, Track 1 only)
All scores come from the official scorer on Track 1 dev (Weighted F1, SoftCons, HardCons), as mean ± sd over 3 seeds. The English data is small (about 3k rows), so base models train in minutes on the Mac (MPS) and large models go to the cluster.

| # | Experiment | Owner |
|---|---|---|
| E0 | Majority and random baselines, plus a simple lexical baseline (TF-IDF/overlap features with logistic regression) | Aditya |
| E1 | Encoders: BERT-base, RoBERTa-base/large, DeBERTa-v3-base/large, ModernBERT-base (large models on the cluster) | Darshil |
| E2 | Argmax vs. joint decoding, applied to every model | Aditya |
| E3 | Consistency loss on/off, on the best encoder | Darshil |
| E4 | Open LLM: LoRA on Qwen2.5-1.5B/7B as a 4-way classifier (cluster); zero-shot and few-shot prompt baselines | Tanay |
| E5 | Ensemble of best encoder and LLM, then joint decoding | Aditya |
| E6 | Hyperparameter sweep (lr × epochs × batch, Optuna) on the grouped validation split, best two encoders | Darshil |
| E7 (stretch) | Learning curve: 25/50/100% of train data | Darshil |

Error analysis (Aditya leads, all contribute):
- confusion matrix
- performance by source (image captions vs. headlines, if derivable) and by phrase type
- lexical-overlap buckets: does the model rely on surface similarity?
- NEGATIVE_OTHER vs. EQUIVALENCE confusions
- examples that were inconsistent before joint decoding
- a phrase-length breakdown
- about 30 hand-annotated error categories

## Code layout (new; the starter kit stays untouched as reference)
```
dico/
  data.py         # load Track 1 CSVs, REV map, grouped train/val split, pair batching
  decode.py       # joint pair decoder + argmax fallback
  train.py        # HF fine-tuning (optional consistency loss, MPS/CUDA)
  llm_lora.py     # LoRA classifier for open LLM (Tanay)
  predict.py      # writes submission CSVs + saves probabilities (.npy) for ensembling
  ensemble.py     # probability averaging
  evaluate.py     # wraps evaluation_functions scorer, appends to results log
  analysis/       # notebooks/scripts for figures + error analysis
scripts/          # run_*.sh and SLURM templates (adapt starter_kit/SLURM/dummy.slurm)
results/log/{aditya,tanay,darshil}.jsonl   # one log per person, so merges never conflict
paper/            # ACL template (reuse latex/task_proposal_v2/acl.sty + .bst)
README.md (project section), requirements.txt
```
- Reuse the official scorer (`evaluation_functions/scorer.py`, `cli.py`). Model loading follows the pattern in `starter_kit/src/trainer/helpers/model.py`.
- Every experiment is one command in `scripts/`, so every number in the paper can be reproduced.

## Keeping three people and three Claude instances in sync
1. **`TRACKER.md`** at the repo root is the single source of truth. It holds:
   - a task table (ID, task, owner, status todo/doing/done/blocked, branch, depends-on, notes), where each person edits only their own rows
   - a "Decisions" log (date, decision)
   - a daily standup section with one line per person per day
2. **`CLAUDE.md`** at the repo root is read automatically by every member's Claude. It states:
   - the project goal, deadline and rubric
   - read `TRACKER.md` first; update your own row on start and finish
   - **never add Claude co-author or attribution lines** to commits, PRs or docs
   - the data rules: no PhrasIS, dev is the test set, tune on the grouped validation split only, never use the singleton artifact
   - the results protocol: append to `results/log/<you>.jsonl` via `dico/evaluate.py`, and never hand-edit numbers into the paper
   - git rules: feature branch per task, small PRs, pull or rebase before editing the tracker, never commit weights, `.env` or the venv
3. Generated tables: `dico/analysis/make_tables.py` merges the three logs into `paper/tables/*.tex`, so the paper always matches the logs.
4. A quick sync whenever a checkpoint closes. Each person also adds a standup line to `TRACKER.md` daily.
5. `notes/<name>.md` holds each person's running lab notebook. Claude instances append to it after each experiment.

## Checkpoint plan
A checkpoint is done only when all of its tasks are `done` in `TRACKER.md`. Inside a checkpoint, people work in parallel. **The report is written only after CP4.** Until then everyone keeps notes in `notes/<name>.md`: what was tried, why, surprises, and failed runs. Results go into `results/log/`. That way the paper is assembled from records instead of being reconstructed from memory.

### CP0: Onboarding and cluster familiarization
- **A0.1 (Aditya): Run the provided starter kit on the CURC cluster (Alpine).**
  - Log in.
  - Create a conda or venv env on Python 3.10–3.12 in `/projects/$USER` (not `$HOME`, because of the quota) from `starter_kit/requirements.txt`. Use an `acompile` node.
  - Adapt `starter_kit/SLURM/dummy.slurm`: partition `aa100` (A100) or `atesting_a100` for quick tests, `--gres=gpu:1`, your allocation account, and `module load anaconda`/`cuda`.
  - Submit the starter-kit encoder smoke test on trial Track 1. Then submit a real run: `distilbert`/`bert-base` on `final_data` Track 1 train, scored on dev with `--reference_path final_data/dev/dico_nli_dev_track1_reference.csv`.
  - Record in `notes/cluster_howto.md`: login, env, partitions, sbatch/squeue/sacct, scratch paths, HF cache location (`HF_HOME` under `/scratch/alpine/$USER`), typical queue waits, and gotchas.
  - This gives the team its cluster runbook and the first real Track 1 baseline numbers.
- A0.2 (Aditya): `TRACKER.md`, `CLAUDE.md`, `.gitignore`, and the `dico/` skeleton, pushed as the first PR.
- A0.3 (Darshil): local env (uv, Python 3.12, MPS patch for local runs); read the starter-kit code; run it locally on Track 1 with `bert-base` to compare against Aditya's cluster run.
- A0.4 (Tanay): local env; data exploration notebook on Track 1 (label distribution, phrase lengths, lexical overlap per label, the singleton artifact check). Record findings in notes.

### CP1: Shared infrastructure
- Aditya:
  - `dico/data.py`: grouped train/val split by `pair_id`, plus tests.
  - `dico/evaluate.py`: wraps the official scorer and logs JSONL.
  - E0 baselines (majority, random, lexical logistic regression).
- Darshil: `dico/train.py`, generalized from the starter kit, with seeds, MPS/CUDA, saved probabilities, and a SLURM template in `scripts/`. It reuses Aditya's runbook.
- Tanay: `dico/decode.py` (joint pair decoding) plus tests: Rev round-trip, and SoftCons = 1 on reversible pairs.
- **Exit:** one end-to-end command (train → predict → official score → log line) works both locally and on CURC.

### CP2: Main experiments
- Darshil: E1 encoder sweep and E6 hyperparameter tuning (cluster); 3 seeds for the final configs.
- Tanay: E4 LLM (`dico/llm_lora.py`, Qwen2.5 LoRA on the cluster; zero-shot and few-shot prompting).
- Aditya: E2 joint decoding applied to every finished model; `dico/ensemble.py` (E5).
- **Exit:** the main results table is fully populated in the logs.

### CP3: Ablations and follow-ups
- Darshil: E3 consistency loss; E7 learning curve (stretch).
- Tanay: LLM prompt or format ablation (e.g. label-word choice, both-direction prompting).
- Aditya: ensemble weight analysis.
- Follow-up experiments driven by early error findings, decided together and logged in the Decisions section.
- **Exit: results freeze.** No new training after this checkpoint.

### CP4: Analysis and code finalization
- Aditya: error analysis (confusions, overlap buckets, inconsistency before vs. after decoding, about 30 hand-labeled errors) and figures.
- Darshil: code README with reproduce commands; fresh-clone reproduction check.
- Tanay: `make_tables.py` to generate LaTeX tables from the logs; finish the related-work bibliography.
- **Exit:** all figures and tables are generated, and the code is reproducible.

### CP5: Report (writing starts only now)
- Sections:
  - Tanay: Introduction and Related Work
  - Darshil: System and Experimental Setup
  - Aditya: Results and Analysis
  - Together: Abstract, Conclusion, Limitations, Ethics
- Everyone writes from `notes/` and the generated tables.
- Each member proofreads another member's section.

### CP6: Polish and submit (by Dec 7)
- Page-limit check, spell-check, cross-references and citations, consistent numbers.
- Clean repo; grep for Claude attribution; submit.

## Paper outline (ACL format)
Assume SemEval system-paper length (about 5 pages plus references) unless the course says otherwise.
1. Abstract
2. Introduction
3. Task and Data (Track 1 scope, stats, the artifact)
4. Related Work
5. System (encoders, LLM, consistency loss, joint decoding)
6. Experimental Setup (splits, hyperparameters, seeds, compute)
7. Results (main table of models × 3 metrics; ablation table)
8. Analysis (confusions, overlap buckets, error categories)
9. Conclusion
10. Limitations
11. Ethics and Disclosure

## Verification
- `pytest` for `dico/decode.py` and `dico/data.py`: the grouped split has no `pair_id` overlap, and the Rev map round-trips.
- Every table number traces to a log line from `dico/evaluate.py`, which uses the official scorer.
- A fresh clone followed by the README commands reproduces at least one main result (Darshil checks this in CP4).
- `git log` has no Claude attribution lines (checked with grep before submitting).

## First steps after approval (Aditya's Claude)
0. **Post the plan first.** Copy this plan to `PLAN.md` at the repo root. Commit it on branch `docs/plan` with no Claude attribution, push, and open a PR with `gh pr create` (no "Generated with Claude Code" line). Send Aditya the PR link.
1. Save a memory: no Claude attribution in this project.
2. Create `TRACKER.md` (with all checkpoints and tasks above assigned), `CLAUDE.md`, `.gitignore`, `notes/`, and the `dico/` skeleton.
3. Prepare the CURC SLURM script and env instructions for A0.1. Aditya runs the cluster login and job submission personally, because that needs credentials and Duo 2FA.
4. Commit without attribution on branch `setup/infra` and open a PR so Tanay and Darshil can start from it.
