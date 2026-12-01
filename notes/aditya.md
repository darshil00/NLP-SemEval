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
