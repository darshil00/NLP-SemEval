#!/bin/bash
# A0.1: run the organizers' starter kit on CURC Alpine.
#   1) smoke test on trial Track 1 (pipeline check only)
#   2) real run: Track 1 train -> official scoring on dev
# Submit from the repo root:  sbatch scripts/curc/starter_kit_track1.slurm
# Account: list yours with `sacctmgr -p show associations user=$USER format=account,partition,qos`.
# QoS must match the partition: aa100 -> gpu-normal (24h) / gpu-long; atesting_a100 -> gpu-testing (1h).
#SBATCH --job-name=dico_a01_starter
#SBATCH --account=ucb-general
#SBATCH --partition=aa100           # A100s; use atesting_a100 (max 1h) for a quick test
#SBATCH --qos=gpu-normal
#SBATCH --gres=gpu:a100-40gb:1    # GRES type is required on aa100 (or gpu:a100_80gb:1)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
mkdir -p logs

module purge
module load miniforge 2>/dev/null || module load anaconda
export CONDA_ENVS_PATH=/projects/$USER/software/conda_envs
conda activate dico

export HF_HOME=/scratch/alpine/$USER/hf_cache
REPO=${SLURM_SUBMIT_DIR}
OUT=/scratch/alpine/$USER/dico_runs/a01_${SLURM_JOB_ID}
mkdir -p "$OUT"

nvidia-smi
cd "$REPO/starter_kit"

echo "=== 1) Smoke test on trial Track 1 ==="
python -u main.py \
  --model_path distilbert-base-multilingual-cased \
  --tokenizer_path distilbert-base-multilingual-cased \
  --do_train --train_path ../trial_data/dico_nli_trial_track1_participant_labeled.csv \
  --do_dev   --dev_path   ../trial_data/dico_nli_trial_track1_participant_labeled.csv \
  --no-do_test \
  --seed 42 --dropout 0.1 --warmup_pcrt 0.01 --lr 5e-5 --batch_size 8 --wd 1e-5 \
  --num_epochs 1 --max_length 128 --no-is_optuna_trial \
  --results_dir "$OUT/smoke" \
  --reference_path ../trial_data/dico_nli_trial_track1_hidden_gold.csv

echo "=== 2) Track 1: train on final train, official score on dev ==="
python -u main.py \
  --model_path bert-base-uncased \
  --tokenizer_path bert-base-uncased \
  --do_train --train_path ../final_data/train/dico_nli_train_track1_participant_labeled.csv \
  --do_dev   --dev_path   ../final_data/dev/dico_nli_dev_track1_participant_labeled.csv \
  --no-do_test \
  --seed 42 --dropout 0.1 --warmup_pcrt 0.06 --lr 3e-5 --batch_size 32 --wd 1e-2 \
  --num_epochs 3 --max_length 64 --no-is_optuna_trial \
  --results_dir "$OUT/track1_bert" \
  --reference_path ../final_data/dev/dico_nli_dev_track1_reference.csv

echo "Outputs in $OUT"
cat "$OUT"/track1_bert/*_official_scores/scores.txt
