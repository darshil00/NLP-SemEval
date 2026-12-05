# TRACKER: DiCo-NLI Track 1 course project (due 2026-12-07)

Plan: `PLAN.md`. Rules for humans and their Claude instances: `CLAUDE.md`.

**Status values:** `todo` · `doing` · `review` (PR open) · `done` · `blocked`. Each person edits **only their own rows** and their own standup line, and pulls before editing.

**Current phase: Coding (C1–C3, in parallel)**

## Done so far (CP0–CP1)
| ID | Task | Owner | Status | Branch / PR | Notes |
|----|------|-------|--------|-------------|-------|
| A0.1 | Starter kit on CURC; `notes/cluster_howto.md` | Aditya | done | cp0/a01-results (#4) | Job 36691277. bert-base dev: F1w .630 / Soft .758 / Hard .643 |
| A0.2 | Repo setup: TRACKER, CLAUDE.md, .gitignore, `dico/` skeleton, notes, CURC scripts | Aditya | done | setup/infra (#2), fix/curc-qos (#3) | |
| A1.1 | `dico/data.py` (grouped split, pair index) and tests | Aditya | done | setup/infra | grouped_split: 2586 train / 456 val rows, no pair overlap |
| A1.2 | `dico/evaluate.py` (official scorer wrapper, JSONL logging) | Aditya | done | setup/infra | `python -m dico.evaluate --pred ... --who ... --exp ... --model ...` |
| A1.3 | E0 baselines: majority, random, lexical LR | Aditya | done | cp1/e0-baselines (#5) | Lexical LR dev: F1w .606 / Soft .805 / Hard .621 |
| A0.3, A0.4 | Local starter-kit run; data-exploration notebook | Darshil, Tanay | dropped | | Superseded by C1 (local runs) and C3 `data_stats.py` |

## Coding phase: one task each, all in parallel (details in `PLAN.md`)
All three tasks depend only on merged code and the run-output contract in `PLAN.md`. If not working in parallel, pick them in the order C1 → C2 → C3.

| ID | Task | Owner | Status | Branch / PR | Depends on | Notes |
|----|------|-------|--------|-------------|------------|-------|
| C1 | Encoder pipeline: `dico/train.py` + `dico/predict.py` (cross-encoder, val-F1 model selection, MPS/CUDA, seeds, consistency loss `--consistency_loss λ` with paired batches, `--optuna N`, `--train_frac`), SLURM template + run script, tests | Darshil | done | c1/encoder-pipeline (#8) | merged code | Covers E1, E3, E6, E7. Merged. 9 tests, local CPU smoke; CURC runs are R1 |
| C2 | LLM member: `dico/llm_lora.py` (Qwen2.5 LoRA classifier; zero/few-shot prompting with answer-word probabilities; `--prompt_variant` for the ablation), SLURM template, tests | Tanay | done | c2/llm-member (#6) | merged code | Covers E4 + prompt ablation. Merged; runs end-to-end on CURC (see R2) |
| C3 | Decoding + ensemble + analysis: `dico/decode.py` (joint pair decoding), `dico/ensemble.py` (val-weighted averaging), `analysis/make_tables.py`, `analysis/errors.py`, `analysis/data_stats.py`; E0 also saves `val_probs.npy`; tests | Aditya | done | c3/decode-ensemble-analysis (#7) | merged code | Covers E2, E5, tables, error analysis. Merged; tested on E0: joint decoding on lexical LR, Soft .805→.877, Hard .621→.653. Also bumps transformers ≥4.56 (needed by llm_lora) |
| C-exit | `pytest` passes; each task runs end-to-end locally on a small model and logs a dev score | all | todo | | C1, C2, C3 | |

## Runs phase: training and benchmarking only (ends in results freeze)
| ID | Task | Owner | Status | Branch / PR | Depends on | Notes |
|----|------|-------|--------|-------------|------------|-------|
| R1 | E1 six encoders × 1 seed → E6 Optuna on best two → final configs × 3 seeds; E3 consistency loss on/off on best encoder × 3 seeds; E7 learning curve (stretch) | Darshil | done | r1/results | C1 | 30 runs logged in results/log/darshil.jsonl (E1 x6 encoders x3 seeds, E1b roberta-large lr 1e-5, E6 deberta-v3 base+large tuned x3 seeds, E3 lambda 0.5 x3 seeds). Optuna on CURC artxpro6000 slices. E7 learning curve (25%/50% x 3 seeds) done: dev F1w .600/.742/.818 at 25/50/100%. 36 runs logged; predictions + probabilities of all runs in results/predictions/ |
| R2 | E4 zero-shot and few-shot prompting; LoRA Qwen2.5-1.5B and 7B × 3 seeds; prompt ablation | Tanay | done | r2/qwen-results (#15) | C2 | All 62 E4 runs logged + consistency-loss arm (λ 0.5, 6 runs). Dev F1w / Soft / Hard: 7B LoRA .835/.840/.823, 7B LoRA+CL .824/.860/.835, 1.5B LoRA+CL .836/.851/.828. Predictions + probs for all 12 LoRA runs in `results/predictions/`. Details in `notes/tanay.md` |
| R3 | E2 joint decoding on every run; E5 ensemble; tables; error analysis (~30 hand-labeled errors) and figures | Aditya | done | r3/analysis (#28) | C3, R1, R2 | E2 (oracle) on all runs with probs; E5 3 ensembles × 3 seeds, members/weights on val; best = DeBERTa-v3-large + base + Qwen-7B LoRA+CL, dev .847/.880/.858; bootstrap per seed; 32 errors labelled (draft, Aditya to confirm). Tables regroup by run folder so joint and argmax lines match. Merged (#28); Qwen cl0.5 rows filled after #29 |

## Report (writing starts after results freeze)
| ID | Task | Owner | Status | Branch / PR | Depends on | Notes |
|----|------|-------|--------|-------------|------------|-------|
| A5.0 | Paper scaffold: `paper/main.tex` (ACL style), `paper/custom.bib` (25 verified refs), section stubs; Task and Data draft (`data.tex`); decoding paragraph in `system.tex`; bootstrap CIs and acc-vs-consistency figure | Aditya | done | a5/paper-scaffold (#13) | | Results/Analysis prose waits for results freeze |
| T5.1 | Introduction and Related Work (incl. bibliography) | Tanay | todo | | R1–R3 | |
| D5.1 | System and Experimental Setup; code README + fresh-clone reproduction check | Darshil | doing | d5/reproduce-update | R1–R3 | setup.tex and REPRODUCE.md filled from the real runs. GPU-hours (1.1 slice-hours) and the E7 design paragraph are in setup.tex. Left: Qwen disclosure (Tanay), system.tex LLM/decoding paragraphs (Tanay/Aditya), fresh-clone check after R3 |
| A5.1 | Results and Analysis | Aditya | doing | r3/analysis (#28), r3/cl-rows | R1–R3 | Results + Analysis written from generated tables; joint decoding reframed as oracle in system.tex; drafts of Abstract, Conclusion and the Intro findings. Paper is ~6.5 content pages: needs ~1.5 pages of cuts (team) |
| A5.2 | Results-independent report drafts: task figure (TikZ), Limitations, Ethics/Disclosure (licenses checked), reproducibility appendix (hyperparameters, verbatim prompts); DRAFTS for owners: Intro + Related Work + LLM paragraph (Tanay), Setup LLM paragraph + Qwen disclosure (Darshil/Tanay) | Aditya | review | a5/report-indep-rebased | | Owners review drafts marked `% DRAFT for <owner>`. Rebased on main; setup.tex conflict resolved keeping Darshil's text, LLM paragraph uses the tuned lrs |
| ALL5 | Abstract, Conclusion, Limitations, Ethics; cross-proofread | all | todo | | above | |

## Polish and submit
| ID | Task | Owner | Status | Branch / PR | Depends on | Notes |
|----|------|-------|--------|-------------|------------|-------|
| ALL6 | Page limit, typos, citations, consistent numbers, clean repo, attribution grep, submit | all | todo | | Report | |

## Review notes (open items)
Reviewers add items here, addressed to the owner. The owner ticks `[x]` when an item is done or answered, with a short reply after "→". Each item stays until it is ticked.

### C2 review: Qwen2.5 LLM member (#6), by Aditya, 2026-12-02 → for Tanay
Overall the code looks solid. All 22 LLM tests pass locally (48/48 in the full suite), including the real Qwen tokenizer check. The leakage rules all hold: training uses only the grouped train part, the epoch is picked on val, dev is read only after the model is fixed, and few-shot examples come from train only.
- [x] **Versions:** `llm_lora.py` needs transformers ≥ 4.56 (`from_pretrained(dtype=...)`, `logits_to_keep`). The C3 PR raises the minimum in `requirements.txt` and caps `peft<1.0`. If the CURC env has an older transformers, reinstall: `pip install -r requirements.txt`. → CURC env has transformers 4.57.6; all runs used it.
- [x] **Cluster load:** `scripts/run_llm.sh` submits about 68 separate jobs, each asking for 3 h on `aa100` (6 tune, 6 LoRA, 8 zero-shot, 48 few-shot), which is a lot of queueing before Dec 7. Suggestion: run all prompt variants and seeds in one job per model size, so the model loads once, and request about `--time=00:30:00` for prompt jobs. → Done: `prompt_bundle.slurm` runs all prompt settings for one model size in one job (1.5B/7B). The rest went to MIG slices with 30-min limits.
- [x] **Paper caveat:** "Reverse" as the BACKWARD answer word (because "Backward" is two tokens) could bias zero-shot predictions. Mention it in Limitations; the `letters_*` variants act as the control. → Noted in `notes/tanay.md` for Limitations. The letters variants are logged as the control.
- [x] **Tracker:** C2 is still `review`, but #6 is merged. Mark it done and track the CURC runs under R2. → Done.

### SoftCons analysis + shared-task rule 1, by Tanay, 2026-12-04 → for Aditya (R3), FYI Darshil
Analysis of the 7B LoRA dev predictions (seed 43, chosen on val), read from `results/predictions/`:
- [x] **NEG is the main source of SoftCons failures:** 232 of 277 reversible pairs are consistent (SoftCons .838). Of the 45 failures, 29 have a NEGATIVE_OTHER prediction on one or both sides, 14 are EQ against FWD/BWD, and 2 are FWD/FWD or BWD/BWD. The official scorer counts any NEG on a reversible pair as inconsistent, including NEG/NEG. Item-level, the six largest errors all involve NEG (EQ→NEG 15, NEG→EQ 15, NEG→FWD 13, FWD→NEG 12, NEG→BWD 12, BWD→NEG 11). Across the 7B seeds, more NEG predictions on related items go with lower SoftCons (23/38/52 → .866/.838/.816). Useful for the error analysis. → Used in Analysis; the same pattern holds for the final ensemble (35 inconsistent pairs: 23 involve NEG, 11 EQ vs. direction, 1 same direction twice).
- [x] **CodaBench Terms, rule 1, likely rules out E2 joint decoding as part of a "rules-followed" system:** "Systems must not use … the link between an instance and its reversed counterpart … Consistency must come from the model, not from a step that copies or mirrors one prediction onto another" (competition 18038, Terms page; test files will have no `pair_id`). Suggest reporting E2 only as a labelled oracle analysis, and keeping argmax as the main system. Team decision, since `CLAUDE.md` still allows the joint decoder. → Agreed (Aditya, 2026-12-04): argmax is the system; joint decoding is a labelled oracle column/section. See Decisions.
- [x] **Rule-compliant ways to raise SoftCons**, all chosen on val: a NEG bias on the saved probabilities (Tanay, next), the consistency loss (E3), the E5 ensemble, and longer LoRA training. Note that swap augmentation adds almost nothing here, because train already contains both directions of all 1,282 reversible pairs; only the 478 NEG rows are one-way. → CL and E5 are in the paper. For the NEG bias: if you still run it, a single global offset on the NEG logit chosen on val is fine; please log it as its own run so the plain ensemble stays visible.
Details and figures: `notes/tanay.md` (2026-12-04 SoftCons entry). The Qwen `.npy` files will be added to `results/predictions/` per the updated `CLAUDE.md` rule.

## Decisions
| Date | Decision |
|------|----------|
| 2026-12-01 | Scope is Track 1 (English) only. Dev is the held-out test set; tuning uses the grouped train/val split. |
| 2026-12-01 | Report written after experiments (CP5), from `notes/` and `results/log/`. |
| 2026-12-01 | No Claude attribution in commits, PRs or docs. |
| 2026-12-01 | The NEGATIVE_OTHER singleton artifact is not exploited; it is reported in the paper. |
| 2026-12-01 | Coding re-split into one task per person (C1 Darshil, C2 Tanay, C3 Aditya), all sharing the run-output contract in `PLAN.md` (`val_probs.npy`, `dev_probs.npy`, `dev.csv`, `config.json`). After coding only runs remain. |
| 2026-12-04 | Joint pair decoding (E2) uses the instance↔reverse link, which CodaBench rule 1 forbids at inference: it is reported only as an oracle analysis. The system is argmax (single models and the val-weighted ensemble). |
| 2026-12-03 | Paper lives in the repo: `paper/main.tex` + sections in `paper/sections/`, references only in `paper/custom.bib` (copy BibTeX from ACL Anthology/arXiv, never from memory). 5-page limit (SemEval system-paper rules); Overleaf can import the folder. |
| 2026-12-01 | Joint decoder keeps all 4 labels for paired rows (3-label restriction would leak via partner existence); its test asserts consistency for pairs decoded to EQ/FWD/BWD, and NEG/NEG pairs are counted and reported. |

## Standup (one line per person per day; newest first)
- 2026-12-04 Aditya (late): #28 merged. Pulled #29 (Tanay's cl0.5 log lines): tables regenerated, Qwen+CL rows filled (1.5B .836/.851/.828, 7B .824/.860/.835), matching the bootstrap; fixed the 'best single-model F1' sentence (1.5B+CL now ties 7B). Next: page cuts (team), confirm error labels.
- 2026-12-04 Aditya: R3 + A5.1 on r3/analysis. Joint decoding as oracle (rule 1). Final system = ensemble DeBERTa-v3-large + base + Qwen-7B LoRA+CL (members and weights on val): dev F1w .847 / Soft .880 / Hard .858; oracle joint adds Soft +.065, Hard +.046 (3/3 seeds significant). CL: small, same-sign gains for all 3 models, mostly not significant per seed. Tanay: please push the 6 cl0.5 log lines; review the Intro findings + appendix prompt note. All: paper is ~6.5 content pages, cuts needed. Next: trimming, confirm error labels.
- 2026-12-03 Aditya (pm): paper on Overleaf. A5.2 PR a5/report-indep: task figure, Limitations, Ethics/Disclosure, appendix; drafts of Intro, Related Work and the LLM paragraphs for Tanay/Darshil to review and own. Paper is ~4.5 content pages before results, so Results+Analysis will need trimming elsewhere. Next: R3 as runs land.
- 2026-12-03 Aditya: C3 merged (#7), marked done. C-exit check: a local distilroberta run from `dico.train` decodes and ensembles fine. A5.0 PR a5/paper-scaffold: paper scaffold + bib (Tanay: refs for Related Work are in `custom.bib`), Task and Data draft, decoding paragraph in `system.tex` (Darshil: please check), bootstrap CIs (E0 LR joint vs argmax: Soft +.072 [.044, .105], Hard +.033 [.014, .054]). Next: R3 when runs land.
- 2026-12-02 Aditya: C3 code done (decode, ensemble, make_tables, errors, data_stats, tests); PR c3/decode-ensemble-analysis. E2 on E0 LR logged. Reviewed C2 (#6): looks correct; suggestions sent to Tanay. Next: R3 once C1/C2 runs land.
- 2026-12-01 Aditya (pm): E0 done (`dico/baselines.py`). Lexical LR nearly matches bert-base, and EQUIV vs. NEG is the hard distinction. Next: E2 once T1.1 decode.py lands.
- 2026-12-01 Aditya: setup merged (#2, #3). A0.1 done on CURC (bert-base dev F1w .630 / Soft .758 / Hard .643). Next: A1.1–A1.3.
- 2026-12-05 Tanay: consistency loss for Qwen LoRA (λ 0.5, #26): SoftCons +.02 and HardCons +.01–.03 at both sizes, F1 mixed (one 7B seed low). Predictions + probs for both arms in `results/predictions/`. Log lines follow from CURC. Next: T5.1 Intro + Related Work.
- 2026-12-04 Tanay: R2 done. All 62 E4 runs logged (#15): LoRA 1.5B/7B × 3 seeds, prompting 2 sizes × 4 variants × k∈{0,4,8}. LoRA ≈ .83 F1w at both sizes; prompting ≤ .54. Notes and findings in `notes/tanay.md`. Next: T5.1 (Intro + Related Work); LLM label-distribution check for R3.
- 2026-12-02 Tanay: C2 code, tests and SLURM scripts written; local val-only smoke runs on Qwen2.5-0.5B. PR #6 open. Next: R2 on CURC (tune → lora, prompt, fewshot).
- 2026-12-01 Tanay:
- 2026-12-04 Darshil (late night): setup.tex now has the learning-curve paragraph and total GPU-hours. Waiting on Aditya (R3) for the decoding paragraph and the fresh-clone check; Tanay for Qwen checkpoints.
- 2026-12-04 Darshil (night): E7 learning curve done (6 runs, 36 log lines): dev F1w 0.600 / 0.742 / 0.818 at 25 / 50 / 100% of the pairs; E7 folders with probabilities in results/predictions/. Next: setup.tex E7 paragraph + GPU-hours, fresh-clone check after R3.
- 2026-12-04 Darshil (late): predictions with probabilities merged (#20), so Aditya can decode and ensemble from git; Tanay's E4 probabilities still to add. D5.1: setup.tex and REPRODUCE.md filled; waiting on R3 for the final numbers and the fresh-clone check.
- 2026-12-04 Darshil (pm): R1 done: 30 runs logged, tuned deberta-v3 and E3 finished, no restarts needed. Best dev F1w: deberta-v3-large + consistency loss .827+-.014. roberta-large unstable (reported). Sending run folders to Aditya for R3. Next: README / fresh-clone check (D5.1).
- 2026-12-04 Darshil: CURC aa100 queue was too long; E1 now running on artxpro6000 MIG slices (all six started immediately). Waiting on results, then picks best two by val F1. E6 dropped for time.
- 2026-12-02 Darshil (pm): C1 merged (#8). Added CURC model pre-download script and REPRODUCE.md draft. Next: R1 on CURC (smoke test, then E1).
- 2026-12-02 Darshil: C1 code, tests, SLURM and run script done on c1/encoder-pipeline; full pytest passes (57). Also fixed a Windows-only path bug in llm_lora (separate commit). Next: PR, then R1 once CURC is ready.
- 2026-12-01 Darshil:
