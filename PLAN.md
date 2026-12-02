# DiCo-NLI course project: plan (due Dec 7)

## Context
This is an NLP course final project. We build a SemEval-2027 Task 2 (DiCo-NLI) style system and write a paper about it. We are not entering the real competition. **Scope: Track 1 (English) only.** The deadline is **2026-12-07**. The team is Aditya, Tanay and Darshil, and each of us uses our own Claude Code instance.

The grading rubric covers:
- paper presentation and length
- experiment validity (no leakage, sensible tuning, shared-task rules followed)
- related work
- enough experiments
- results and error analysis
- documented code that reproduces the paper

**No Claude attribution anywhere.** Commits, PRs and the paper must not carry a `Co-Authored-By: Claude` line or any other Claude attribution.

## Where we are now (2026-12-01)
- Done and merged: repo setup, CURC runbook (`notes/cluster_howto.md`), `dico/data.py` (grouped split, `REV`, `REV_PERM`, `pair_index`), `dico/evaluate.py` (official scorer + JSONL log), E0 baselines (`dico/baselines.py`).
- Reference numbers on dev (F1w / SoftCons / HardCons): bert-base starter kit .630 / .758 / .643; lexical LR .606 / .805 / .621. Pilot paper: DeBERTa-v3-base .75 / .84 / .79.
- Track 1 data:
  - Train: 3042 rows = 1282 reversible pairs (both directions) + 478 NEGATIVE_OTHER rows.
  - Dev: 660 rows = 277 pairs + 106 NEGATIVE_OTHER rows.
  - Grouped split of train: 2586 train / 456 val rows, no `pair_id` overlap.
- **Dev is our held-out test set.** All tuning, early stopping, model selection and ensemble weights use the grouped val split.
- **Artifact:** NEGATIVE_OTHER items have no reversed partner, so "pair_id appears once" leaks the label. We never use it; we report it in the paper.
- Rules: no PhrasIS; disclose every external model or dataset in `notes/<you>.md`.

## Core idea for the paper
Directional consistency can be **built into the system**, not only learned.
1. **Joint pair decoding:** for each reversible pair (a, b), pick L maximizing log p_a(L) + log p_b(REV(L)); set a = L, b = REV(L). Rows without a partner keep argmax.
2. **Direction-aware training:** symmetric consistency loss on paired batches:
   CE_a + CE_b + λ · ½ [KL(p_a ‖ p_b[REV_PERM]) + KL(p_b[REV_PERM] ‖ p_a)].
3. **Model-family comparison:** fine-tuned encoders vs. a decoder LLM (LoRA and prompting), plus an ensemble of both.

## Experiment matrix
All scores come from the official scorer on Track 1 dev, reported as mean ± sd over 3 seeds for anything in the main tables.

| # | Experiment | Code (task) | Runs by |
|---|---|---|---|
| E0 | Majority, random-prior, lexical LR | `dico/baselines.py` (done) | Aditya (done) |
| E1 | Encoders: BERT-base, RoBERTa-base/large, DeBERTa-v3-base/large, ModernBERT-base | C1 | Darshil |
| E2 | Argmax vs. joint decoding, applied to every run | C3 | Aditya |
| E3 | Consistency loss on/off (best encoder) | C1 | Darshil |
| E4 | Qwen2.5 LoRA classifier (1.5B/7B) + zero-shot and few-shot prompting | C2 | Tanay |
| E5 | Ensemble (best encoder + LLM), then joint decoding | C3 | Aditya |
| E6 | Optuna sweep (lr × epochs × batch) on grouped val, best 2 encoders | C1 | Darshil |
| E7 (stretch) | Learning curve, 25/50/100% of train | C1 | Darshil |
| LLM ablation | Prompt format: label words, with/without label definitions, k = 0/4/8 shots | C2 | Tanay |

## Shared run-output contract (this is what makes the three coding tasks independent)
Every model run, whatever produced it, writes one folder `results/runs/<exp_id>/` (gitignored), where `exp_id` looks like `E1_deberta-v3-base_s42`:

| File | Content |
|---|---|
| `val_probs.npy` | float array (456, 4): model trained on the grouped **train** part, predicting the grouped **val** part. Rows in `grouped_split(load_split("train"))[1]` order |
| `dev_probs.npy` | float array (660, 4) on dev. Rows in `load_split("dev")` order |
| `dev.csv` | argmax predictions in submission format (`instance_id,label`), as `baselines.write_predictions` writes it |
| `config.json` | model name, seed, hyperparameters, train fraction, λ, prompt variant, etc. |

- Columns are always in `dico.data.LABELS` order: EQUIVALENCE, FORWARD_ENTAILMENT, BACKWARD_ENTAILMENT, NEGATIVE_OTHER. Rows sum to 1.
- The producing script scores `dev.csv` itself with `dico.evaluate.score_and_log(..., decoding="argmax")`.
- Joint decoding and ensembling (C3) read only these files, so they work on any model, including E0 today.

## Coding phase: one task per person, all three in parallel
Each task is sized for one Claude Code session. All three depend only on the merged `dico/data.py`, `dico/evaluate.py` and the contract above, so they can be built at the same time.

### C1 (Darshil): encoder training pipeline
Files: `dico/train.py`, `dico/predict.py`, `scripts/curc/train_encoder.slurm`, `scripts/run_encoders.sh`, `tests/test_train.py`.
- **Cross-encoder:** input `[CLS] text1 [SEP] text2 [SEP]` → `AutoModelForSequenceClassification` with 4 labels. Model and tokenizer loading follow `starter_kit/src/trainer/helpers/model.py` (pad-token fix, dropout config).
- **Training:** AdamW, linear warmup, grad clip 1.0 (as in the starter kit). Seeds fixed for python/numpy/torch. Device cuda > mps > cpu.
- **Model selection:** train on the grouped train part; pick the best epoch by **val weighted F1**; never look at dev during training.
- **Consistency loss (E3):** flag `--consistency_loss λ` (0 = off). With λ > 0, batches are built from whole pairs (both directions in the same batch, using `pair_index`); NEGATIVE_OTHER rows go into batches with CE only. Loss = CE_a + CE_b + λ · symmetric KL as in the core idea, using `REV_PERM` to reorder p_b.
- **Hyperparameter sweep (E6):** flag `--optuna N` runs N trials over lr × epochs × batch size, objective = val weighted F1.
- **Learning curve (E7):** flag `--train_frac {0.25,0.5,1.0}` samples whole pairs (and NEG rows) from the grouped train part.
- **Outputs:** the contract above, then `score_and_log` on dev. `dico/predict.py` reloads a saved checkpoint and writes `val_probs.npy`/`dev_probs.npy`/`dev.csv` (so cluster jobs can train and predict separately).
- **Cluster:** a SLURM template parameterised by model, seed, λ, train fraction (adapt `scripts/curc/starter_kit_track1.slurm`); `run_encoders.sh` lists the E1/E3/E7 job submissions.
- **Tests:** the consistency term is 0 when p_b[REV_PERM] = p_a and > 0 otherwise; paired batches never split a pair; a 1-epoch smoke run with a tiny HF model on ~32 rows produces correctly shaped, row-normalised probability files.

### C2 (Tanay): LLM member
Files: `dico/llm_lora.py`, `scripts/curc/llm.slurm`, `tests/test_llm.py`.
- **LoRA classifier (E4):** `AutoModelForSequenceClassification` on Qwen2.5-1.5B and Qwen2.5-7B (classification head on the last token) with a `peft` LoRA adapter (`h = Wx + (α/r)·BAx`; flags for r, α, dropout, target modules q/k/v/o). Set the pad token. Same training rules as C1: grouped train part, best epoch by val weighted F1, seeds, bf16 on the cluster.
- **Prompting (E4):** `--mode prompt --shots k` with Qwen2.5-Instruct. The prompt defines the 4 labels and asks for one answer word; the probabilities are the softmax over the next-token logits of the four answer words (each must be a single, distinct token). Few-shot examples come from the grouped **train** part only, label-balanced, fixed by seed. No dev text in any prompt.
- **Prompt ablation:** `--prompt_variant` switches label words (names vs. letters A–D) and with/without label definitions; k ∈ {0, 4, 8}.
- **Outputs:** the contract above (`val_probs.npy` too, so the ensemble can weight the LLM), then `score_and_log` on dev.
- **Cluster:** SLURM template for LoRA and prompt runs (7B needs an A100).
- **Tests:** answer words map to distinct single tokens; few-shot examples never come from dev or val; with a tiny random Qwen2 checkpoint, both modes write (N, 4) row-normalised probabilities.
- Disclose Qwen2.5 checkpoints in `notes/tanay.md`.

### C3 (Aditya): decoding, ensembling and analysis tools
Files: `dico/decode.py`, `dico/ensemble.py`, `dico/analysis/make_tables.py`, `dico/analysis/errors.py`, `dico/analysis/data_stats.py`, `tests/test_decode.py`, `tests/test_ensemble.py`.
- **E0 contract:** make `baselines.py` also save `val_probs.npy` (LR fitted on the grouped train part), so C3 can be built and tested on E0 before any other model exists.
- **Joint decoding (E2):** `joint_decode(probs, pairs)` as in the core idea, keeping all 4 labels (restricting paired rows to 3 labels would leak via partner existence). CLI `python -m dico.decode --run results/runs/<exp_id>` writes `dev_joint.csv`, scores it with `decoding="joint"`, and prints how many pairs ended as NEG/NEG (the official SoftCons counts those as inconsistent).
- **Ensemble (E5):** average `*_probs.npy` from several runs; weights chosen by grid search on `val_probs.npy` (val weighted F1), then applied to `dev_probs.npy`; scores both argmax and joint decoding.
- **Tables:** `make_tables.py` reads all `results/log/*.jsonl`, groups by exp/model/decoding, writes mean ± sd LaTeX tables to `paper/tables/`.
- **Error analysis:** `errors.py` produces the confusion matrix, F1 by lexical-overlap bucket and by phrase length, pairs inconsistent before vs. after joint decoding, and a CSV of ~30 sampled errors for hand labeling. `data_stats.py` prints the dataset table (label counts, lengths, the singleton artifact count) for the Task and Data section.
- **Tests:** REV round-trips; argmax-consistent pairs are unchanged; every pair decoded to EQ/FWD/BWD is consistent; rows outside pairs keep argmax; HardCons never drops below argmax on random probabilities; ensemble weights sum to 1 and never read dev labels.

### If you can't work in parallel
Pick tasks in this order: **C1 → C2 → C3**.
- C1 first: encoder runs are the most numerous and E2, E3, E5 and E6 all need them, so the cluster should start on them as early as possible.
- C2 second: the 7B LoRA jobs are the slowest single runs.
- C3 last: it only consumes the run folders, and it can be developed against E0 in the meantime.

**Coding exit:** `pytest` passes, and one command per task works end-to-end locally on a small model (train/prompt → contract files → dev score logged → joint decode → table).

## Runs phase (no new code; launch scripts and log results)
- Darshil: E1 all six encoders × 1 seed → best two get E6 Optuna → final configs × 3 seeds; E3 on the best encoder × 3 seeds; E7 if time allows.
- Tanay: E4 zero-shot and few-shot prompting; LoRA 1.5B and 7B × 3 seeds; the prompt ablation.
- Aditya: E2 on every finished run; E5 ensemble; regenerate tables; error analysis and figures.
- **Exit: results freeze.** No new training after this point.

## Report and submission
- Sections: Tanay (Introduction, Related Work), Darshil (System, Experimental Setup), Aditya (Results, Analysis); together: Abstract, Conclusion, Limitations, Ethics. Written from `notes/` and generated tables; each member proofreads another's section.
- Code README with reproduce commands and a fresh-clone check (Darshil).
- Final polish by Dec 7: page limit, citations, consistent numbers, clean repo, grep for Claude attribution.

## Keeping three people and three Claude instances in sync
- `TRACKER.md` is the single source of truth; each person edits only their own rows and standup line.
- `CLAUDE.md` holds the rules every Claude follows.
- Results go only through `dico.evaluate` into `results/log/<you>.jsonl`; paper tables are generated from those logs.
- `notes/<you>.md` is each person's lab notebook, appended after every experiment.

## Paper outline (ACL format, ~5 pages + references)
1. Abstract
2. Introduction
3. Task and Data (Track 1 scope, stats, the artifact)
4. Related Work
5. System (encoders, LLM, consistency loss, joint decoding, ensemble)
6. Experimental Setup (splits, hyperparameters, seeds, compute)
7. Results (main table of models × 3 metrics; ablation table)
8. Analysis (confusions, overlap buckets, error categories)
9. Conclusion
10. Limitations
11. Ethics and Disclosure

## Verification
- `pytest` covers data, evaluate, baselines, train, LLM and decode/ensemble.
- Every table number traces to a log line written by `dico.evaluate` with the official scorer.
- A fresh clone plus the README commands reproduces at least one main result.
- `git log` has no Claude attribution lines.
