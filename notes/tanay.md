# Lab notebook: Tanay

Append one entry per experiment or decision, newest at the bottom. The paper is written from these notes.

Template:
### YYYY-MM-DD: <task ID> <short title>
- **What / why:**
- **Command / config:** (script, model, seed, branch@commit)
- **Result:** (log line in `results/log/tanay.jsonl`)
- **Observations / surprises:**
- **External resources used:** (models, datasets; must be disclosed in the paper)

### 2026-12-02: C2 LLM member (code + local smoke runs)
- **What / why:** `dico/llm_lora.py` (LoRA classifier and prompting), `tests/test_llm.py`, `scripts/curc/llm.slurm`, `scripts/run_llm.sh`.
- **Command / config:** smoke runs on a Mac (mps), val only, Qwen2.5-0.5B(-Instruct); these are pipeline checks, not paper results. Prompting used `names_defs`.
- **Result:** prompting val weighted F1: 0 shots .161, 4 shots .135 (seed 42). LoRA (3 epochs, lr 2e-4, seed 42) val weighted F1 0.741, best epoch 3. Dev was not read and nothing was logged.
- **Observations / surprises:**
  - "Backward" is two tokens in Qwen2.5, so the answer words are Equal / Forward / Reverse / Other (or A–D).
  - The low 0.5B score is a model bias, not a bug: zero-shot predicts Forward on 440 of 456 val rows. The first 24 rows gave identical answers on CPU fp32 with batch size 1 and 24.
  - LoRA lr is picked on grouped val (`run_llm.sh tune`); seeds change the few-shot examples, and zero-shot is deterministic (one run).
- **External resources used:** Qwen2.5-0.5B, Qwen2.5-0.5B-Instruct (smoke only); planned for R2: Qwen2.5-1.5B, 7B and their Instruct versions.

### 2026-12-04: R2 E4 Qwen2.5 runs on CURC (LoRA + prompting + prompt ablation)
- **What / why:** the full E4 grid from `PLAN.md`. LoRA classifier on Qwen2.5-1.5B and 7B (lr tuned on grouped val, then 3 seeds), and zero/few-shot prompting with Qwen2.5-1.5B/7B-Instruct over 4 prompt variants (`names_defs`, `names_nodefs`, `letters_defs`, `letters_nodefs`) × k ∈ {0, 4, 8}. 62 dev runs, all in `results/log/tanay.jsonl` (exp `E4`, argmax decoding).
- **Command / config:**
  - Tune: `llm.slurm --mode lora --grad_checkpointing --lr {5e-5,1e-4,2e-4[,4e-4]} --seed 42 --val_only` (val only, dev not read).
  - LoRA: `llm.slurm --mode lora --model Qwen/Qwen2.5-{1.5B,7B} --grad_checkpointing --lr <tuned> --seed {42,43,44}`; defaults r=16, α=32, dropout .05, q/k/v/o, 5 epochs, best epoch on val.
  - Prompting: `scripts/curc/prompt_bundle.slurm` (one job per model size, loops variants × k × seeds), plus single `llm.slurm --mode prompt` jobs for the 1.5B `letters_*` runs. k=0 is deterministic, so one run (seed 42).
  - Hardware: A100 80GB (`aa100`), RTX Pro 6000 MIG slices (`artxpro6000`, 24/48 GB); torch 2.15 + CUDA 13.2, transformers 4.57.6.
- **Tuning (val weighted F1):** 1.5B: 5e-5 .764, 1e-4 .786, 2e-4 .792, **4e-4 .802** (chosen; top of the grid, so a higher lr might do better). 7B: 5e-5 .816, **1e-4 .828** (chosen), 2e-4 .799.
- **Result (dev, mean ± sd over 3 seeds):**
  - LoRA 1.5B: F1w .825 ± .015, Soft .829 ± .017, Hard .799 ± .018.
  - LoRA 7B: F1w .835 ± .005, Soft .840 ± .025, Hard .823 ± .024.
  - Best prompting: 7B `names_defs` k=8, F1w .537 ± .032 (Soft .371, Hard .331). 7B prompting ranges .34–.54 F1w; 1.5B prompting .15–.29 mean F1w (near chance).
- **Observations / surprises:**
  - LoRA beats prompting by about 0.3 F1w at both sizes. Going from 1.5B to 7B barely moves LoRA F1w (+.010), but it raises Hard consistency (+.024) and cuts the F1w seed sd from .015 to .005.
  - For 7B prompting, more shots help: k=8 is best in every variant, and k=4 beats k=0 in all but `letters_nodefs` (.403 vs .414). Label definitions help with names (k8: .537 vs .435) more than with letters (.485 vs .426). Names beat letters when definitions are given.
  - 1.5B prompting consistency is erratic, with Soft ranging from .007 (`letters_nodefs` k0) to .895 (`names_defs` k4 s44) at near-chance F1w. Hypothesis: the model collapses onto one answer word. Collapse onto a directional label makes every reversed pair inconsistent (Soft ≈ 0), and collapse onto a symmetric label makes them all "consistent". Not yet verified: check the predicted-label distribution in the `dev.csv` files on CURC (the 0.5B smoke run predicted Forward on 440/456 val rows). If confirmed, it goes in the analysis.
  - Re-running the 7B LoRA seeds on Dec 4 reproduced the Dec 3 dev scores exactly (F1w .8325/.8404/.8307), so a fixed seed reproduces the same result.
  - Seven 1.5B `letters_*` prompt runs were logged twice, because a bundle job and single jobs overlapped on A100 and RTX Pro. Scores differ by ≤ .01 F1w (bf16 numerics on different GPUs). `make_tables` keeps the latest entry per run folder.
  - Caveat for Limitations: BACKWARD's answer word is "Reverse" (since "Backward" is two tokens), which may bias zero-shot predictions. The `letters_*` variants are the control.
- **External resources used:** Qwen2.5-1.5B, Qwen2.5-7B, Qwen2.5-1.5B-Instruct, Qwen2.5-7B-Instruct (Hugging Face, Apache-2.0); libraries: transformers, PEFT (LoRA). No external data; few-shot examples come from the grouped train part only.

### 2026-12-04: SoftCons error analysis of Qwen2.5-7B LoRA (dev, analysis only)
- **What / why:** why SoftCons is .84, and which fixes are allowed. Analysis of existing predictions only; nothing new was trained or selected.
- **Command / config:** seed 43 (val F1w .8293, tied with 44; the lower seed was chosen). Pairs taken from the dev reference; the scorer's rule is that a pair is consistent only for EQ/EQ or FWD/BWD (`evaluation_functions/metrics.py`).
- **Result:** 232/277 pairs consistent. Of the 45 failures, 29 involve NEG, 14 are EQ vs FWD/BWD, 2 repeat a direction. Pair matrix (original → flipped): EQ/EQ 69, FWD/BWD 85, BWD/FWD 78, NEG/NEG 9, rest ≤ 5 each. Item-level top errors all involve NEG. 7B seeds: false-NEG on related items 23/38/52, SoftCons .866/.838/.816. The 1.5B seeds follow this less cleanly.
- **Observations / surprises:**
  - The model rarely confuses direction (2/277 pairs); the weak spot is related vs unrelated (NEG).
  - The CodaBench Terms (rule 1) forbid using the instance–reverse link at inference, so E2 joint decoding can't count as a rules-followed system (flagged to Aditya in TRACKER review notes).
  - Train already contains both directions of all 1,282 reversible pairs (2,564 rows); only the 478 NEG rows are one-way. Swap augmentation is therefore nearly redundant.
  - Next: a NEG bias on probabilities, chosen on val, applied to dev once.
- **External resources used:** none new.

### 2026-12-04: R2 follow-up: consistency loss for Qwen LoRA (code)
- **What / why:** `--consistency_loss λ` in `dico/llm_lora.py`, the same loss as the encoder E3 (`dico.train.make_batches` + `batch_loss` are reused, so there is one implementation): batches hold whole training pairs, loss = [Σ CE + λ Σ symKL(p_a, REV·p_b)] / n_rows, NEG rows get CE only. Motivation: 29 of the 45 inconsistent dev pairs involve NEG, and nothing in the plain LoRA loss ties the two directions together.
- **Design (fixed before running, mirrors Darshil's E3):** λ = 0.5 fixed (not tuned), same tuned lr (1.5B 4e-4, 7B 1e-4), 5 epochs, best epoch on val, seeds 42/43/44. The off arm is the existing E4 LoRA runs. Run name `E4_qwen2.5-<size>-lora-cl0.5_s<seed>`; `consistency_loss` is in config and log, so make_tables keeps the arms apart. All runs are reported whatever they show.
- **Checks:** λ = 0 reproduces the previous training exactly (bitwise-equal val probabilities and losses against main); new tests cover name/config/log, determinism, that λ > 0 changes training, and flag validation. Full suite: 70 passed, 2 skipped.
- **Caveat to carry into the paper:** on deberta-v3-large the E3 gains were within one sd and absent on val (Darshil's notes), so a Qwen result is also needed before claiming the loss helps.
- **Launcher:** `LR_1_5B=4e-4 LR_7B=1e-4 bash scripts/run_llm.sh cl` (add partition/GRES flags as needed).

### 2026-12-05: R2 result: consistency loss for Qwen LoRA (λ = 0.5, on/off)
- **What / why:** the on arm of the E3-style ablation for Qwen, designed in the 2026-12-04 entry (λ = 0.5 fixed in advance, same tuned lr, 5 epochs, best epoch on val, seeds 42/43/44). The off arm is the E4 LoRA runs. Predictions + probabilities for both arms are in `results/predictions/E4_qwen2.5-*-lora{,-cl0.5}_s*`. The dev scores below were re-checked from those files with the official scorer.
- **Command / config:** `llm.slurm --mode lora --model Qwen/Qwen2.5-{1.5B,7B} --grad_checkpointing --lr {4e-4,1e-4} --seed {42,43,44} --consistency_loss 0.5` on RTX Pro 6000 MIG slices; about 1.6 min (1.5B) and 5 min (7B) per run. Code at cb41ae4.
- **Result (dev, mean ± sd over 3 seeds; off → on):**
  - 1.5B: F1w .824 ± .015 → .836 ± .008; SoftCons .829 ± .017 → .851 ± .011; HardCons .799 ± .017 → .828 ± .014.
  - 7B: F1w .835 ± .005 → .824 ± .032; SoftCons .840 ± .025 → .860 ± .015; HardCons .823 ± .024 → .835 ± .004. Mean val F1w .829 → .833.
  - Per seed, 7B on: F1w .842 / .788 / .843 (seed 43 picked epoch 3; val .822). 1.5B on: .827 / .841 / .841.
- **Observations / surprises:**
  - Consistency rises at both sizes (SoftCons +.02, HardCons +.01 to +.03), in the same direction as the encoder E3 (deberta-v3-large: Soft +.017, Hard +.014). Each difference is about one sd at 3 seeds, so it isn't conclusive alone, but the sign agrees across three models.
  - F1 isn't reliably affected: +.012 at 1.5B, −.010 at 7B. The 7B drop comes from one seed (43, F1w .788); the other two seeds beat every plain 7B run. That seed is reported as is (it isn't diverged under the val < 0.5 rule).
  - 7B + CL has the best HardCons of any single model so far (.835, vs .833 for deberta-v3-large E3) and the lowest HardCons sd (.004).
  - With CL, 7B picks epoch 3–4 instead of 4–5, and 1.5B still picks epoch 5.
  - Paper sentence (draft): "The consistency loss raised SoftCons and HardCons by about 0.01–0.03 for both Qwen sizes, matching the encoder result, with no reliable effect on weighted F1."
- **For R3 (Aditya):** both 7B arms are ensemble candidates; choose on val. The NEG bias is applied inside the ensemble.
- **Note:** the 6 log lines for these runs were left out of the merged commit by mistake (the edited log was stashed on CURC before the commit). They are added in a follow-up commit from CURC. Until then `make_tables` won't show the cl0.5 rows.
- **External resources used:** none new.
