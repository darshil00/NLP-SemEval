# SemEval Project Team 18 at SemEval-2027 Task 2 (DiCo-NLI), Track 1 (English)

This is the code for our NLP course final project, a system for **SemEval-2027 Task 2: Directionally Consistent Fine-Grained NLI (DiCo-NLI)**, Track 1 (English).
The team is Aditya Gupta, Tanay Raj and Darshil Shah, at the University of Colorado Boulder.

Every number in our paper comes from a line in `results/log/*.jsonl`, written with the official scorer. The paper's tables and figures are generated from those logs by the scripts in `dico/analysis/`. The final predictions and class probabilities are committed, so the headline results can be checked in a couple of minutes without a GPU (see [Verify the results](#verify-the-results-no-gpu-about-2-minutes)).

## The task in brief

Each item is an ordered pair of short phrases `(text1, text2)`. A system predicts one of four labels:

| Label | Meaning | Example |
|---|---|---|
| `EQUIVALENCE` (EQ) | same meaning | *Red double decker bus* / *A red two story bus* |
| `FORWARD_ENTAILMENT` (FWD) | text1 entails text2 (text1 is more specific) | *A black dog* → *A dog* |
| `BACKWARD_ENTAILMENT` (BWD) | text2 entails text1 | *A dog* → *A black dog* |
| `NEGATIVE_OTHER` (NEG) | unrelated, contradictory or only loosely related | *Black bird* / *Blue bird* |

**Pairs in both orders.** Every EQ, FWD or BWD pair also appears in the reverse order. The two labels are linked: EQ stays EQ, and FWD and BWD swap.

**Metrics.** The official scorer reports three scores:
- **Weighted F1:** item-level accuracy over the four labels.
- **SoftCons:** whether the two predictions for a pair agree with each other, whatever the gold labels are.
- **HardCons:** whether both orders of a pair are predicted correctly.

The data, the task definition and the official scorer are by the task organizers: https://github.com/ilopezgazpio/SemEval-2027-Task-X-DiCo-NLI (CodaBench: https://www.codabench.org/competitions/18038/). Their files are kept unmodified in `final_data/`, `trial_data/`, `evaluation_functions/` and `starter_kit/`.

## Our approach

- **Fine-tuned encoders** (`dico/train.py`). We train six cross-encoders: BERT-base, RoBERTa-base and -large, DeBERTa-v3-base and -large, and ModernBERT-base. The two best by validation F1 are then tuned with Optuna.
- **LLMs** (`dico/llm_lora.py`). We use Qwen2.5-1.5B and Qwen2.5-7B in two ways:
  - as LoRA-tuned four-way classifiers;
  - prompted zero- and few-shot, comparing four prompt variants.
- **Consistency loss** (`--consistency_loss λ`). Training batches are built from whole pairs. For each reversible pair we add a symmetric KL term that pushes the prediction for one order to match the reversed prediction for the other. We apply it to DeBERTa-v3-large and to both Qwen sizes, with λ = 0.5.
- **Ensemble** (`dico/ensemble.py`). The final system averages member probabilities. The weights are chosen by grid search on the validation split, and each instance gets its own argmax.
- **Joint pair decoding** (`dico/decode.py`). This chooses one label for both orders of a pair together. It is **an oracle analysis only**: it uses the link between an item and its reversed partner, which the task rules forbid at inference, so it is not part of our system.

### Main results

These are on the development set, which we use as our test set. Each value is the mean ± sd over seeds 42, 43 and 44. All of them can be regenerated with `python -m dico.analysis.make_tables`.

| System | Weighted F1 | SoftCons | HardCons |
|---|---|---|---|
| Lexical logistic-regression baseline | 0.606 | 0.805 | 0.621 |
| DeBERTa-v3-large, tuned | 0.818 ± 0.006 | 0.865 ± 0.022 | 0.819 ± 0.016 |
| Qwen2.5-7B-Instruct, prompted (8 shots) | 0.537 ± 0.032 | 0.371 ± 0.086 | 0.331 ± 0.068 |
| Qwen2.5-7B, LoRA | 0.835 ± 0.005 | 0.840 ± 0.025 | 0.823 ± 0.024 |
| **Final: ensemble of DeBERTa-v3-large, DeBERTa-v3-base and Qwen2.5-7B LoRA with the consistency loss** | **0.847 ± 0.010** | **0.880 ± 0.017** | **0.858 ± 0.010** |

The full table, the ablations (prompts, consistency loss, learning curve) and the paired-bootstrap tests are written to `paper/tables/`.

## Repository layout

```text
dico/                     our code
  data.py                 loading, label algebra (rev), leakage-free grouped train/val split
  evaluate.py             runs the official scorer and appends one JSON line to results/log/<who>.jsonl
  baselines.py            E0: majority, random (label prior), lexical logistic regression
  train.py                E1/E3/E6/E7: encoder fine-tuning, consistency loss, Optuna, learning curve
  predict.py              re-create run outputs from a saved encoder checkpoint
  pick_best.py            choose the encoders to tune by VALIDATION F1
  llm_lora.py             E4: Qwen2.5 LoRA classifier and prompting (+ consistency loss)
  ensemble.py             E5: validation-weighted probability ensemble
  decode.py               E2: joint pair decoding (oracle analysis)
  analysis/
    make_tables.py        paper tables from the logs
    figures.py            accuracy-vs-consistency figure
    bootstrap.py          paired bootstrap significance tests
    errors.py             confusion matrix, overlap/length buckets, error sample for hand labelling
    data_stats.py         dataset statistics table
tests/                    pytest suite (runs offline on tiny models)
scripts/                  run_encoders.sh, run_llm.sh (Slurm job launchers), curc/ (CU Boulder Alpine setup and job files)
results/
  log/<who>.jsonl         every scored run: one line per prediction file (the source of all reported numbers)
  predictions/<run>/      final runs: dev.csv, config.json, val_probs.npy, dev_probs.npy
  hand_labels/            hand-labelled error categories for the final system (seed 42)
paper/tables, paper/figures   generated tables and figures
REPRODUCE.md              exact cluster commands behind the encoder results
notes/                    per-member experiment notes (what was run, why, what was surprising)
PLAN.md, TRACKER.md       project plan, task tracker and team decisions
```

### Run IDs

A run folder is named `<exp>_<model>_s<seed>[_suffix]`, for example `E6_deberta-v3-large_s43` or `E7_deberta-v3-large_s42_f0.25`.

| Exp | What it is |
|---|---|
| E0 | Baselines (majority, random, lexical LR) |
| E1 / E1b | Six encoders with default settings; E1b is RoBERTa-large at lr 1e-5 |
| E2 | Joint pair decoding (oracle), applied to existing runs |
| E3 | DeBERTa-v3-large + consistency loss (λ = 0.5) |
| E4 | Qwen2.5 LoRA (`-lora`, `-lora-cl0.5` with the consistency loss) and prompting |
| E5 | Ensembles |
| E6 | Optuna-tuned DeBERTa-v3-base and -large |
| E7 | Learning curve (25% / 50% of the training pairs) |

Every run writes `results/runs/<run>/{val_probs.npy, dev_probs.npy, dev.csv, config.json}` and one log line. `config.json` holds all hyperparameters, the selected epoch and the validation score. `results/runs/` is not committed. The final runs are copied to `results/predictions/`.

## Setup

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt     # torch, transformers>=4.56,<5, peft, optuna, scikit-learn, ...
pytest                                 # about 75 tests, offline, about 15 s
```

Python 3.10–3.12 works. On a Mac the code uses `mps`, and on the cluster it uses CUDA. Our cluster runs used PyTorch 2.15 (CUDA 13.2) and Transformers 4.57.6. For setting up on CU Boulder Alpine, see `notes/cluster_howto.md` and `scripts/curc/setup_env.sh`.

## Verify the results (no GPU, about 2 minutes)

**1. Re-score the final system with the official scorer.** The output should match the logged line for this run in `results/log/aditya.jsonl` (seed 42: weighted F1 0.8531, SoftCons 0.8736, HardCons 0.8520):

```bash
python -m evaluation_functions \
  --gold final_data/dev/dico_nli_dev_track1_reference.csv \
  --predictions "results/predictions/E5_deberta-v3-large+deberta-v3-base+qwen7b-lora-cl_s42/dev.csv" \
  --output-dir /tmp/dico_scores
```

**2. Rebuild the final ensemble from the committed member probabilities.** The ensemble picks its weights on validation only, giving 0.2/0.1/0.7 and validation F1 0.8409. Its `dev.csv` is byte-identical to the committed one:

```bash
mkdir -p results/runs && cp -r results/predictions/* results/runs/
python -m dico.ensemble --seed 42 --name check --no_log --runs \
  results/runs/E6_deberta-v3-large_s42 results/runs/E6_deberta-v3-base_s42 results/runs/E4_qwen2.5-7b-lora-cl0.5_s42
cmp results/runs/E5_check_s42/dev.csv "results/predictions/E5_deberta-v3-large+deberta-v3-base+qwen7b-lora-cl_s42/dev.csv" && echo identical
```

Seeds 43 and 44 work the same way. Each committed `results/predictions/E5_*/config.json` lists its members and weights.

**3. Regenerate the paper's tables and figure from the logs:**

```bash
python -m dico.analysis.make_tables      # prints every system and writes paper/tables/{main,prompts,conloss,curve,bootstrap}.tex
python -m dico.analysis.figures          # paper/figures/acc_vs_cons.{pdf,png}
python -m dico.analysis.data_stats       # paper/tables/data_stats.tex
```

## Reproduce from scratch

Training needs a GPU. Each command trains on the grouped training part, chooses the epoch and settings on the grouped validation part, predicts dev once, scores it with the official scorer and appends a log line. Add `--who <name>` to choose the log file.

```bash
# Baselines (E0)
python -m dico.baselines --who aditya

# Encoders (E1, then tuning, consistency loss and learning curve on the best ones by validation F1)
python -m dico.train --model microsoft/deberta-v3-large --seed 42 --exp E1
python -m dico.pick_best --exp E1 --seed 42 --top 2
python -m dico.train --model microsoft/deberta-v3-large --seed 42 --exp E6 --optuna 12
python -m dico.train --model microsoft/deberta-v3-large --seed 42 --exp E3 --consistency_loss 0.5
python -m dico.train --model microsoft/deberta-v3-large --seed 42 --exp E7 --train_frac 0.5

# Qwen2.5 (E4): learning-rate grid on validation only, then final runs, prompting, consistency loss
python -m dico.llm_lora --mode lora --model Qwen/Qwen2.5-7B --lr 1e-4 --val_only
python -m dico.llm_lora --mode lora --model Qwen/Qwen2.5-7B --lr 1e-4 --seed 42 --grad_checkpointing
python -m dico.llm_lora --mode lora --model Qwen/Qwen2.5-7B --lr 1e-4 --seed 42 --grad_checkpointing --consistency_loss 0.5
python -m dico.llm_lora --mode prompt --model Qwen/Qwen2.5-7B-Instruct --shots 8 --prompt_variant names_defs --seed 42

# Ensemble (E5), joint-decoding oracle (E2), significance and error analysis
python -m dico.ensemble --seed 42 --name deberta-v3-large+deberta-v3-base+qwen7b-lora-cl --runs <member run folders>
python -m dico.decode --all
python -m dico.analysis.bootstrap --a results/runs/<A> --b results/runs/<B>     # B - A, paired over pairs
python -m dico.analysis.bootstrap --run results/runs/<run>                     # joint oracle vs argmax
python -m dico.analysis.errors --run "results/runs/E5_deberta-v3-large+deberta-v3-base+qwen7b-lora-cl_s42"
```

Some notes:
- Every configuration in the paper was run with seeds 42, 43 and 44.
- The batch launchers that ran all of them on the cluster are `scripts/run_encoders.sh` (steps `e1 seeds e6 tuned e3 e7`) and `scripts/run_llm.sh` (steps `tune lora prompt fewshot cl`). Set `DRY=1` to print the job commands without submitting.
- The selected hyperparameters are in each run's `config.json`. The exact cluster sequence for the encoders is in `REPRODUCE.md`.
- The bootstrap comparisons in the paper are listed in `BOOT_ROWS` in `dico/analysis/make_tables.py`.
- Run times on one RTX PRO 6000 MIG slice:
  - an encoder run takes 1–3 minutes;
  - a Qwen LoRA run takes about 1.6 minutes for 1.5B and 5 minutes for 7B on A100 80GB GPUs or the same slices.

## Experimental-validity rules the code enforces

- **Dev is our test set.** It is never used for training, early stopping, tuning, model selection or ensemble weights. All of these use a validation split of the training file: 15% of pairs, roughly stratified by label and **grouped by `pair_id`**, so the two orders of a pair are never split (`dico.data.grouped_split`). Dev is predicted once per final model.
- **Only the official scorer is used.** Every score goes through `dico.evaluate` and is logged, and the tables are generated from the logs, never typed by hand.
- **There is no partner-existence shortcut.** In the released data, every NEGATIVE_OTHER row lacks a reversed partner, so "this pair_id appears once" would reveal the label. No model, feature or decoder uses it. Models see one ordered pair at a time.
- **No PhrasIS data is used,** per the task rules. We also use no external datasets and no API models. All models are open-weight Hugging Face checkpoints: `bert-base-uncased`, `roberta-base`, `roberta-large`, `microsoft/deberta-v3-base`, `microsoft/deberta-v3-large`, `answerdotai/ModernBERT-base`, `Qwen/Qwen2.5-{1.5B,7B}` and `Qwen/Qwen2.5-{1.5B,7B}-Instruct`.
- **No seed was dropped or rerun because of its dev score.** Failed or unstable runs are documented in `REPRODUCE.md` and `notes/`.

## Team and contributions

| Member | Main contributions |
|---|---|
| Aditya Gupta | Data loading and grouped split, scoring/logging, baselines, ensemble, joint-decoding oracle, analysis (tables, figure, bootstrap, error analysis) |
| Tanay Raj | Qwen2.5 LoRA and prompting, LLM consistency loss, consistency analysis |
| Darshil Shah | Encoder training, consistency loss, Optuna tuning, learning curve, cluster pipeline |

## Acknowledgments

We thank the DiCo-NLI organizers for the data, the official scorer and the starter kit (`final_data/`, `evaluation_functions/`, `starter_kit/`, used unmodified). Training ran on the Alpine high-performance computing resource at the University of Colorado Boulder.
