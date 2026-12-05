# Final dev predictions (committed exception to "logs only")

Dev-set predictions for the final Qwen2.5 LoRA runs (E4, R2): 1.5B and 7B, seeds 42/43/44, and for the
encoder runs (R1, Darshil): `E1_*` (six encoders, seeds 42/43/44), `E1b_roberta-large_*` (lr 1e-5),
`E6_deberta-v3-{base,large}_*` (Optuna-tuned, seeds 42/43/44) and `E3_deberta-v3-large_*_cl0.5`
(consistency loss, seeds 42/43/44) and `E7_deberta-v3-large_*_f0.25|f0.5` (learning curve, seeds 42/43/44).
Ensembles (R3, Aditya): `E5_*` (three ensembles × seeds 42/43/44; members, weights and val F1 in `config.json`; the final system is
`E5_deberta-v3-large+deberta-v3-base+qwen7b-lora-cl_*`). Rebuild with `python -m dico.ensemble --seed <s> --name <name> --runs <members>`.
The oracle `dev_joint.csv` files are not committed; `python -m dico.decode --all` recreates them. Encoder scores are in `results/log/darshil.jsonl`.
Each folder holds `dev.csv` (official `instance_id,label` format, argmax decoding) and the
run's `config.json`. The encoder folders also hold `val_probs.npy` (456 x 4, grouped val part) and
`dev_probs.npy` (660 x 4), so joint decoding and the ensemble can run from git (`.gitignore` has an exception
for `.npy` under this folder). TODO(Tanay): add `val_probs.npy` and `dev_probs.npy` for the E4 folders above;
they are still only in the gitignored `results/runs/` on CURC. Scores are in `results/log/<who>.jsonl`.
To decode or ensemble them, copy the folders into the (gitignored) working folder first, so outputs such as
`dev_joint.csv` do not land in the committed ones: `mkdir -p results/runs && cp -r results/predictions/* results/runs/`,
then `python -m dico.decode --all`. Folders without `dev_probs.npy` (the E4 runs, for now) are skipped.

Validate one: `python -m evaluation_functions --gold final_data/dev/dico_nli_dev_track1_reference.csv --predictions results/predictions/<run>/dev.csv --output-dir /tmp/scores`
