# Final predictions

These are the final run of every configuration reported in the paper, with seeds 42, 43 and 44. They are committed so that every reported score can be re-checked, and joint decoding and ensembling can be re-run, without retraining.

Each folder `<exp>_<model>_s<seed>[_suffix]` holds:

| File | Content |
|---|---|
| `dev.csv` | dev predictions in the official `instance_id,label` format (independent argmax per instance) |
| `config.json` | every setting of the run, the selected epoch, and the validation score |
| `val_probs.npy` | class probabilities on the grouped validation split (456 × 4) |
| `dev_probs.npy` | class probabilities on dev (660 × 4) |

The probability columns follow `dico.data.LABELS`. The prompting runs and the baselines are not included; their scores are in the logs.

| Folders | Runs |
|---|---|
| `E1_*`, `E1b_roberta-large_*` | six encoders with default settings; RoBERTa-large at lr 1e-5 |
| `E6_deberta-v3-{base,large}_*` | Optuna-tuned DeBERTa-v3 |
| `E3_deberta-v3-large_*_cl0.5` | DeBERTa-v3-large with the consistency loss (λ = 0.5) |
| `E7_deberta-v3-large_*_f0.25`, `_f0.5` | learning curve (25% / 50% of the training pairs) |
| `E4_qwen2.5-{1.5b,7b}-lora_*`, `-lora-cl0.5_*` | Qwen2.5 LoRA, without and with the consistency loss |
| `E5_*` | ensembles; members and weights are in `config.json` |

The final system is `E5_deberta-v3-large+deberta-v3-base+qwen7b-lora-cl_*`. The scores of all runs are in `results/log/<who>.jsonl`.

**Re-score one run:**
```bash
python -m evaluation_functions --gold final_data/dev/dico_nli_dev_track1_reference.csv \
  --predictions results/predictions/<run>/dev.csv --output-dir /tmp/scores
```

**Decode or ensemble.** First copy the folders to the working directory, so outputs do not land here:
```bash
mkdir -p results/runs && cp -r results/predictions/* results/runs/
python -m dico.decode --all --no_log                   # joint-decoding oracle -> dev_joint.csv
python -m dico.ensemble --seed <s> --name <name> --no_log --runs <member folders>
```
