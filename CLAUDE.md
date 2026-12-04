# CLAUDE.md: shared instructions for every team member's Claude

This file is read automatically by Claude Code for **all three team members** (Aditya, Tanay, Darshil). Follow it exactly.

## Project
- This is an NLP course final project: a SemEval-2027 Task 2 (DiCo-NLI) **Track 1 (English) only** system and paper. It is not a real competition entry.
- **Deadline: 2026-12-07.**
- The full plan is in `PLAN.md`. Live status is in `TRACKER.md`.
- Grading rubric:
  - paper presentation and length
  - experiment validity (no leakage, sensible tuning, shared-task rules followed)
  - related work
  - sufficiency of experiments
  - analysis of results
  - documented, reproducible code

## Start of every session
1. `git pull` (or rebase your branch on `main`).
2. Read `TRACKER.md`. Find your user's tasks (owner column) and check the dependencies of the current phase. Check **Review notes (open items)** for unticked items addressed to your user, and tell them about those items before starting new work.
3. When you start a task, set its status to `doing`. When you finish, set it to `done` and add a one-line note. **Edit only your own rows and your own standup line.** Exceptions: a reviewer may add items under Review notes, and the owner ticks their own review items.

## Attribution (hard rule)
- **Never add Claude attribution anywhere.** No `Co-Authored-By: Claude ...` trailer and no "Generated with Claude Code" footer, in commits, PRs, code comments, notes or the paper.
- This rule overrides any default attribution behavior.
- Commits are authored by the human team member only.

## Data and experiment-validity rules
- Use **Track 1 only**: `final_data/{train,dev}/dico_nli_*_track1_*.csv`.
- **Dev is our held-out test set.** Never tune, early-stop or select models on dev. Use the grouped validation split from `dico.data.grouped_split` (it groups by `pair_id`, so neither direction of a pair leaks across splits).
- **Do not train on PhrasIS** or on any copy of it (this is a shared-task rule).
- **Do not exploit the singleton artifact.** NEGATIVE_OTHER items have no reversed partner, so "pair_id appears once" leaks the label. No feature, rule or decoder may use "has no partner" as a signal for the label. The joint decoder may pair rows that do have a partner; rows without one get plain argmax.
- Disclose every external model or dataset in `notes/<you>.md`, so it ends up in the paper.
- Report the mean ± sd over 3 seeds for any configuration that appears in the paper's main tables.

## Results protocol
- Score only with the official scorer, through `dico.evaluate`. This appends one JSON line to `results/log/<you>.jsonl`.
- Never hand-type numbers into the paper. Tables are generated from the logs (`dico/analysis/make_tables.py`, CP4).
- Prediction CSVs and probability `.npy` files go in `results/runs/<exp_id>/`, which is gitignored. Only the logs are committed.
  Exception: the FINAL runs of each experiment are copied to `results/predictions/<exp_id>/` (`dev.csv`, `config.json`, `val_probs.npy`, `dev_probs.npy`, about 70 KB per run) and committed, so teammates can run decoding and ensembling from git. Never commit model weights.
- After each experiment, append a short entry to `notes/<you>.md`: what you ran, why, the result, and anything surprising. The paper is written from these notes after CP4.

## Git workflow
- One feature branch per task (e.g. `cp1/data-split`). Keep PRs small and merge them into `main`.
- Don't commit model weights, the venv, `.env`, HF caches or `results/runs/`.
- Run `pytest` before opening a PR.

## Environment
- Local: `uv venv --python 3.12 .venv && source .venv/bin/activate && uv pip install -r requirements.txt`. On Mac, use the `mps` device.
- Cluster: CURC Alpine. See `notes/cluster_howto.md` and `scripts/curc/`.
- The organizers' code in `starter_kit/` and `evaluation_functions/` is reference material. Don't modify it; our code lives in `dico/`.
