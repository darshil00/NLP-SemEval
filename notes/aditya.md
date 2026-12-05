# Lab notebook: Aditya

Append one entry per experiment or decision, newest at the bottom. The paper is written from these notes.

Template:
### YYYY-MM-DD: <task ID> <short title>
- **What / why:**
- **Command / config:** (script, model, seed, branch@commit)
- **Result:** (log line in `results/log/aditya.jsonl`)
- **Observations / surprises:**
- **External resources used:** (models, datasets; must be disclosed in the paper)

### 2026-12-01: A0.1 starter kit on CURC
- **What / why:** Ran the organizers' starter kit on Alpine to learn the cluster workflow and get a first Track 1 reference point.
- **Command / config:** `sbatch scripts/curc/starter_kit_track1.slurm` (job 36691277). Trial smoke test, then bert-base-uncased on Track 1 train scored on dev; lr 3e-5, bs 32, wd 0.01, warmup 0.06, 3 epochs, max_len 64, seed 42.
- **Result:** final epoch on dev: F1w 0.630 / SoftCons 0.758 / HardCons 0.643 (epoch 1: 0.479/0.621/0.495; epoch 2: 0.614/0.773/0.632). Not logged to results/log, because this is the organizers' code run outside dico.evaluate and is exploratory only.
- **Observations / surprises:** Pilot DeBERTa-v3-base was F1 .75 / SoftCons .84 / HardCons .79, but without the NEGATIVE_OTHER class, so it isn't directly comparable. About 24% of reversible dev pairs are inconsistent under argmax, which is the headroom for joint decoding (E2). Note that dev was evaluated every epoch; no selection was made on it.
- **External resources used:** bert-base-uncased (HF), distilbert-base-multilingual-cased (smoke test only).

### 2026-12-01: A1.3 E0 baselines
- **What / why:** Lower bounds for the results table, plus a lexical model to test how far surface overlap gets on this task.
- **Command / config:** `python -m dico.baselines --who aditya` (`dico/baselines.py`).
  - Majority: train majority label. FORWARD and BACKWARD tie at 881, broken by label order, so it predicts FORWARD_ENTAILMENT.
  - Random: sampled from the train label prior, seeds 42/43/44.
  - Lexical LR: TF-IDF word 1–2-grams of text1 and text2 in separate feature blocks, plus 17 asymmetric overlap features (lengths, coverage each way, subset/substring each way, char-3gram overlap). C was chosen on the grouped val split from {0.01…10}; val weighted F1 was best at C=3 (0.624). Refit on full train, scored once on dev. It's deterministic, so there is one run.
  - No feature uses pair_id or partner existence.
- **Result (dev, in `results/log/aditya.jsonl`):**

  | Model | F1w | SoftCons | HardCons |
  |---|---|---|---|
  | majority | 0.129 | 0.000 | 0.000 |
  | random-prior (3 seeds) | 0.273 ± 0.013 | 0.260 ± 0.023 | 0.096 ± 0.008 |
  | lexical LR | 0.606 | 0.805 | 0.621 |
- **Observations / surprises:**
  - **The lexical LR is almost as good as fine-tuned bert-base** (A0.1 starter kit: 0.630 / 0.758 / 0.643), and has *higher* SoftCons. Surface overlap explains a lot of this dataset. This is a good paper point and motivates the overlap-bucket error analysis (A4.1).
  - Per-label F1: FORWARD 0.75, BACKWARD 0.73, EQUIVALENCE 0.45, NEGATIVE_OTHER 0.38. The direction labels are easy, because length and coverage asymmetry gives them away. EQUIVALENCE vs. NEGATIVE_OTHER is the hard part: 42 of 174 gold EQUIVALENCE items were predicted NEGATIVE_OTHER, and 28 of 106 NEGATIVE_OTHER items were predicted EQUIVALENCE.
  - Lexical LR probabilities are saved (`results/runs/E0_lexical_lr_s42/dev_probs.npy`) for E2 (joint decoding).
- **External resources used:** none.

### 2026-12-02: C3 decoding, ensemble and analysis tools; first E2 result
- **What / why:** Built the tools that turn any run folder into the paper's E2/E5 numbers, tables and error analysis, and tested them on E0 before the encoder and LLM runs exist.
  - `dico/decode.py`: joint pair decoding.
  - `dico/ensemble.py`: weights chosen on grouped val.
  - `dico/analysis/{make_tables,errors,data_stats}.py`.
  - E0 now also writes `val_probs.npy` and `config.json` (run contract).
- **Command / config:** `python -m dico.decode --run results/runs/E0_lexical_lr_s42`. Decoding uses all 4 labels per pair: argmax over L of log p_a(L) + log p_b(REV(L)).
- **Result (dev, lexical LR):**

  | Decoding | F1w | SoftCons | HardCons |
  |---|---|---|---|
  | argmax | 0.606 | 0.805 | 0.621 |
  | joint | 0.608 | 0.877 | 0.653 |

  - 28 of 277 pairs changed; inconsistent pairs went from 54 to 34.
  - **All 34 remaining inconsistencies are NEG/NEG pairs**, which official SoftCons counts as inconsistent.
- **Observations / surprises:**
  - **Joint decoding can only raise HardCons.** A pair that is fully correct under argmax is already consistent, so it's never changed. This is tested, and it's a nice point for the paper.
  - **The remaining SoftCons gap is entirely NEG/NEG**, so the EQ-vs-NEG confusion is the bottleneck for consistency too.
  - **Error analysis on E0 (joint):**
    - Confusion is now perfectly symmetric for FWD/BWD (145/145 correct).
    - EQ is confused with NEG 42×, and NEG is predicted EQ 28×.
    - F1 is lowest on low-overlap pairs (0.52 vs. 0.66 mid, 0.64 high) and on long pairs (9+ tokens: 0.52).
    - Example error: "a black and white photo" / "a monochrome photograph" (EQ predicted FWD). Paraphrase without word overlap is where a lexical model fails, so encoders should help here.
  - **Dataset fact (`data_stats.py`):** all 478 train and 106 dev NEG rows are singletons, and no non-NEG row is. That confirms the artifact; it is only reported, never used. Mean phrase length is about 3 tokens. For FWD, text1 is longer than text2 (3.48 vs. 2.40 tokens), which explains why direction is easy for the lexical model.
  - **Contract detail:** E0 LR's `val_probs.npy` comes from the model fit on the grouped train part, while its dev model is the full-train refit that was originally logged. LR is not an E5 ensemble member.
- **Review of C2 (Tanay, #6):**
  - The leakage rules and the contract are respected.
  - Suggestions:
    - Raise the transformers floor to ≥4.56 (done in this PR).
    - Batch the prompt runs: about 68 separate 3-hour jobs is a lot of queueing.
    - Note "Reverse" as the BWD answer word in Limitations.
    - Mark C2 done.
- **External resources used:** none.

### 2026-12-03: A5.0 paper scaffold, references, bootstrap, C-exit check
- **C-exit check (C1 → C3):** `python -m dico.train --model distilroberta-base --epochs 1 --no_log` on the full data wrote val/dev probabilities of shape (456,4)/(660,4); `dico.decode` and `dico.ensemble` (with E0 LR) ran on it without changes. One epoch is undertrained (val F1w 0.255), so the scores mean nothing; the folders were deleted and nothing was logged.
- **Paired bootstrap** (`dico/analysis/bootstrap.py`, 1000 resamples, a reversible pair is one resampling unit, NEG rows are single units). E0 lexical LR, joint − argmax on dev:

  | Metric | Δ | 95% CI |
  |---|---|---|
  | F1w | +0.002 | [−0.008, +0.013] |
  | SoftCons | +0.072 | [+0.044, +0.105] |
  | HardCons | +0.033 | [+0.014, +0.054] |

  Joint decoding improves both consistency metrics significantly at no cost in F1. The full-sample metrics match the official scorer exactly (tested).
- **Figure:** `dico/analysis/figures.py` plots F1w vs. SoftCons per system with an arrow from argmax to joint (`paper/figures/acc_vs_cons.pdf`).
- **Literature, for Related Work and the bib** (all entries in `paper/custom.bib`, copied from ACL Anthology/arXiv/doi.org exports):
  - The data's lineage is iSTS (SemEval-2016 Task 2), whose chunk relations EQUI/SPE1/SPE2 correspond to EQ/FWD/BWD, then PhrasIS.
  - The organizers' pilot is "Assessing Logical Coherence of LLMs via Fine-Grained NLI" (LREC 2026). The task page calls it "Assessing Logical Consistency in Fine-Grained NLI"; the Anthology title is the former.
  - SemEval-2024 Task 2 (NLI4CT-P) is the closest earlier SemEval task to score consistency.
  - Li et al. (2019) is the precedent for our consistency loss.
- **SemEval system-paper guidelines:** ≤5 pages plus references; title "Team at SemEval-2027 Task 2: …"; self-contained task description; "focus more on results and analysis"; report ablations and baselines. The task page also requires disclosing all external models, prompts and data, and whether models are open-weight.
- **Data examples noticed while drafting:** ("of people", "of six people") and ("Living room or den", "Living room") are both labeled FWD in train. The first looks reversed, so it's a candidate for the `noise` error category.
- **External resources used:** distilroberta-base (C-exit check only, not reported).

### 2026-12-03: A5.2 report drafts that don't depend on results
- **What / why:** the R1/R2 runs hadn't produced results yet, so I wrote every part of the paper that doesn't need encoder or LLM numbers.
  - **Mine and joint:**
    - task figure (`paper/figures/task.tex`, TikZ);
    - Limitations;
    - Ethics and Disclosure, covering what the task page requires: model licenses checked on the HF API (BERT, ModernBERT and Qwen2.5 are Apache-2.0; RoBERTa and DeBERTa-v3 are MIT), no API models, no PhrasIS;
    - appendix with the hyperparameter table and the prompts, generated verbatim from `dico.llm_lora.instruction()`.
  - **Drafts for owners**, marked `% DRAFT for <owner>`:
    - Introduction and Related Work, for Tanay;
    - the LLM paragraph in System and the LLM hyperparameter paragraph in Setup, for Tanay and Darshil.
- **Observations:**
  - **Page budget is tight.** Sections 1–5 already take about 3.5 pages, and Results and Analysis need about 1.5–2. Expect to trim Setup, which repeats the split description from Task and Data, and Related Work, or move the hyperparameter details to the appendix.
  - **The course AI-assistance statement is left as a team TODO** in `ethics.tex`.

### 2026-12-04: R3 + A5.1 (results, analysis, oracle decision)
- **Decision:** joint decoding (E2) uses the instance↔reverse link, which CodaBench rule 1 forbids at inference (Tanay's review note; I couldn't open the CodaBench page to check the quote myself). It's reported only as an oracle. The system is argmax.
- **E2 (oracle):** `cp -r results/predictions/* results/runs/ && python -m dico.decode --all` on every run with probabilities. SoftCons rises for every model (≈ +4 to +17 points), HardCons never drops, F1 changes little.
- **E5:** members and weights chosen on val only. Best by val: E6 DeBERTa-v3-large (.815) and Qwen-7B LoRA+CL (.833). Three ensembles fixed before looking at dev, each per seed (s42 with s42, …):
  - large+base+Qwen-7B-CL: dev .847 ± .010 / .880 ± .017 / .858 ± .010 (final system);
  - large+Qwen-7B-CL: .839 / .866 / .844;
  - encoder-only large+base: .832 / .876 / .835.
- **Bootstrap (per seed, 1000 resamples), mean diff and seeds significant:**
  - consistency loss: DeBERTa-l Soft +.017 (1/3), Hard +.013 (0/3); Qwen-1.5B Soft +.022 (0/3), Hard +.029 (1/3); Qwen-7B Soft +.020 (1/3), Hard +.012 (1/3), F1 −.010 (one seed significantly worse);
  - ensemble vs DeBERTa-l: F1 +.029 (2/3), Hard +.039 (2/3);
  - oracle joint on the ensemble: Soft +.065 (3/3), Hard +.046 (3/3).
- **Errors (ensemble s42, argmax):** 96/660.
  - NEG recall 66/106; FWD↔BWD swaps only 3.
  - 35 inconsistent pairs: 23 involve NEG, 11 EQ vs. direction, 1 same direction twice. Joint fixes 19 (16 fully correct); 16 end NEG/NEG.
  - Draft categories for 32 sampled errors in `results/hand_labels/errors_E5_s42.csv`: specificity 12, noise 8, eq_vs_related 5, knowledge 4, paraphrase 2, quantity 1. **I still have to confirm these.**
- **Code:** `make_tables` now groups by run folder minus seed. Joint lines (model = HF checkpoint) and argmax lines (model = Tanay's name) didn't line up before. It writes main/prompts/conloss/curve/bootstrap tables. The main-table prompt row is chosen by val F1. The figure shows 8 systems.
- **Surprise:** the noisy NEG gold labels (e.g. "Nigeria lawmaker"/"Nigerian MP" = NEG) likely cap NEG accuracy.
- **Paper:** ~6.5 content pages; needs about 1.5 pages of cuts.
- 2026-12-05: committed the 9 E5 ensemble folders to `results/predictions/` (dev.csv, config.json with members/weights/val F1, val/dev probs; the oracle dev_joint.csv is not committed). Ethics compute fixed: encoders ran on RTX PRO 6000 MIG slices and Qwen on A100 80GB + MIG slices, not "A100s"; Qwen GPU-hours still TODO (Tanay).
