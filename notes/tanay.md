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
