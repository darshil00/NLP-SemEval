# Final dev predictions (committed exception to "logs only")

Dev-set predictions for the final Qwen2.5 LoRA runs (E4, R2): 1.5B and 7B, seeds 42/43/44.
Each folder holds `dev.csv` (official `instance_id,label` format, argmax decoding) and the
run's `config.json`. Scores are in `results/log/tanay.jsonl`. Probabilities (`.npy`) and all
other run outputs stay in the gitignored `results/runs/` on CURC.

Validate one: `python -m evaluation_functions --gold final_data/dev/dico_nli_dev_track1_reference.csv --predictions results/predictions/<run>/dev.csv --output-dir /tmp/scores`
