# TRACKER: DiCo-NLI Track 1 course project (due 2026-12-07)

Plan: `PLAN.md`. Rules for humans and their Claude instances: `CLAUDE.md`.

**Status values:** `todo` · `doing` · `review` (PR open) · `done` · `blocked`. Each person edits **only their own rows** and their own standup line, and pulls before editing.

**Current checkpoint: CP0**

## CP0: Onboarding and cluster familiarization
| ID | Task | Owner | Status | Branch / PR | Depends on | Notes |
|----|------|-------|--------|-------------|------------|-------|
| A0.1 | Run the provided starter kit on the CURC cluster (trial smoke test, then Track 1 train→dev); write `notes/cluster_howto.md` | Aditya | done | cp0/a01-results | A0.2 | Job 36691277. bert-base dev: F1w .630 / Soft .758 / Hard .643. Runbook updated |
| A0.2 | Repo setup: TRACKER, CLAUDE.md, .gitignore, `dico/` skeleton, notes, CURC scripts | Aditya | done | setup/infra (#2), fix/curc-qos (#3) | | |
| A0.3 | Local env (uv, Python 3.12); read the starter kit; run it locally on Track 1 with bert-base (MPS or CPU) and compare with A0.1 | Darshil | todo | | A0.2 | The starter kit has no MPS support; record what is needed |
| A0.4 | Local env; Track 1 data-exploration notebook (labels, phrase lengths, lexical overlap per label, singleton-artifact check) | Tanay | todo | | A0.2 | Put it in `dico/analysis/` |

## CP1: Shared infrastructure
| ID | Task | Owner | Status | Branch / PR | Depends on | Notes |
|----|------|-------|--------|-------------|------------|-------|
| A1.1 | Finalize `dico/data.py` (grouped split, pair index) and its tests | Aditya | done | setup/infra | A0.2 | grouped_split: 2586 train / 456 val rows, no pair overlap |
| A1.2 | Finalize `dico/evaluate.py` (official scorer wrapper, JSONL logging) | Aditya | done | setup/infra | A0.2 | `python -m dico.evaluate --pred ... --who ... --exp ... --model ...` |
| A1.3 | E0 baselines: majority, random, lexical logistic regression | Aditya | review | cp1/e0-baselines | A1.1, A1.2 | Lexical LR dev: F1w .606 / Soft .805 / Hard .621 (close to bert-base) |
| D1.1 | `dico/train.py`: HF fine-tuning with seeds, MPS/CUDA, saved probabilities, early stopping on the grouped val split; SLURM template | Darshil | todo | | A0.1, A1.1 | |
| D1.2 | `dico/predict.py`: CSV and `.npy` probability outputs | Darshil | todo | | D1.1 | |
| T1.1 | `dico/decode.py`: joint pair decoding plus argmax fallback; tests (Rev round-trip, SoftCons = 1 on reversible pairs) | Tanay | todo | | A1.1 | |
| CP1-exit | One command runs train → predict → score → log, both locally and on CURC | all | todo | | all above | |

## CP2: Main experiments
| ID | Task | Owner | Status | Branch / PR | Depends on | Notes |
|----|------|-------|--------|-------------|------------|-------|
| D2.1 | E1 encoder sweep: BERT-base, RoBERTa-base/large, DeBERTa-v3-base/large, ModernBERT-base | Darshil | todo | | CP1 | |
| D2.2 | E6 hyperparameter sweep (Optuna) on the grouped val split, best 2 encoders; 3 seeds for final configs | Darshil | todo | | D2.1 | |
| T2.1 | E4 `dico/llm_lora.py`: Qwen2.5 LoRA classifier (cluster) plus zero-shot and few-shot prompting | Tanay | todo | | CP1 | |
| A2.1 | E2 argmax vs. joint decoding on every model | Aditya | todo | | T1.1, D2.1 | |
| A2.2 | E5 `dico/ensemble.py`: probability averaging plus joint decoding | Aditya | todo | | D2.1, T2.1 | |

## CP3: Ablations and follow-ups (ends in results freeze)
| ID | Task | Owner | Status | Branch / PR | Depends on | Notes |
|----|------|-------|--------|-------------|------------|-------|
| D3.1 | E3 consistency loss on/off (best encoder, 3 seeds) | Darshil | todo | | CP2 | |
| D3.2 | E7 learning curve, 25/50/100% (stretch) | Darshil | todo | | CP2 | |
| T3.1 | LLM prompt and format ablation | Tanay | todo | | T2.1 | |
| A3.1 | Ensemble-weight analysis; follow-ups chosen from early error findings | Aditya | todo | | A2.2 | |

## CP4: Analysis and code finalization
| ID | Task | Owner | Status | Branch / PR | Depends on | Notes |
|----|------|-------|--------|-------------|------------|-------|
| A4.1 | Error analysis: confusions, overlap buckets, inconsistency before vs. after decoding, ~30 hand-labeled errors, figures | Aditya | todo | | CP3 | |
| D4.1 | Code README with reproduce commands; fresh-clone reproduction check | Darshil | todo | | CP3 | |
| T4.1 | `dico/analysis/make_tables.py` (logs → LaTeX tables); related-work bibliography | Tanay | todo | | CP3 | |

## CP5: Report (writing starts here)
| ID | Task | Owner | Status | Branch / PR | Depends on | Notes |
|----|------|-------|--------|-------------|------------|-------|
| T5.1 | Introduction and Related Work | Tanay | todo | | CP4 | |
| D5.1 | System and Experimental Setup | Darshil | todo | | CP4 | |
| A5.1 | Results and Analysis | Aditya | todo | | CP4 | |
| ALL5 | Abstract, Conclusion, Limitations, Ethics; cross-proofread | all | todo | | above | |

## CP6: Polish and submit
| ID | Task | Owner | Status | Branch / PR | Depends on | Notes |
|----|------|-------|--------|-------------|------------|-------|
| ALL6 | Page limit, typos, citations, consistent numbers, clean repo, attribution grep, submit | all | todo | | CP5 | |

## Decisions
| Date | Decision |
|------|----------|
| 2026-12-01 | Scope is Track 1 (English) only. Dev is the held-out test set; tuning uses the grouped train/val split. |
| 2026-12-01 | Report written after experiments (CP5), from `notes/` and `results/log/`. |
| 2026-12-01 | No Claude attribution in commits, PRs or docs. |
| 2026-12-01 | The NEGATIVE_OTHER singleton artifact is not exploited; it is reported in the paper. |

## Standup (one line per person per day; newest first)
- 2026-12-01 Aditya (pm): E0 done (`dico/baselines.py`). Lexical LR nearly matches bert-base, and EQUIV vs. NEG is the hard distinction. Next: E2 once T1.1 decode.py lands.
- 2026-12-01 Aditya: setup merged (#2, #3). A0.1 done on CURC (bert-base dev F1w .630 / Soft .758 / Hard .643). Next: A1.1–A1.3.
- 2026-12-01 Tanay:
- 2026-12-01 Darshil:
