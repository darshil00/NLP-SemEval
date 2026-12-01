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
