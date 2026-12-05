# Running on CU Boulder Alpine (CURC)

All training in the paper ran on the CU Boulder Alpine cluster. The files in this folder set up the environment and submit one run per Slurm job. The step-by-step launchers are `scripts/run_encoders.sh` and `scripts/run_llm.sh`.

| File | Purpose |
|---|---|
| `setup_env.sh` | create the Python environment on the cluster (run once, on a compile node) |
| `download_models.sh` | pre-download the Hugging Face checkpoints to scratch storage |
| `train_encoder.slurm` | one `dico.train` run; arguments are passed through |
| `llm.slurm` | one `dico.llm_lora` run; arguments are passed through |
| `prompt_bundle.slurm` | several prompting runs in one job |
| `starter_kit_track1.slurm` | the organizers' starter kit on Track 1 (pipeline check) |

## Setup
```bash
ssh <identikey>@login.rc.colorado.edu
acompile                                   # do not install or run anything heavy on login nodes
cd /projects/$USER && git clone <this repository> && cd NLP-SemEval
bash scripts/curc/setup_env.sh
bash scripts/curc/download_models.sh
mkdir -p logs                              # Slurm opens the log file before the job starts
```

| Path | Use |
|------|-----|
| `$HOME` | small quota; config only |
| `/projects/$USER` | repository clone and environments |
| `/scratch/alpine/$USER` | Hugging Face cache, checkpoints, run outputs (purged periodically) |

## Submitting jobs
```bash
sbatch scripts/curc/train_encoder.slurm --model microsoft/deberta-v3-base --seed 42 --exp E1
squeue -u $USER
sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS
```

- **Account.** The default CU Boulder allocation is `ucb-general`. To list yours, run `sacctmgr -p show associations user=$USER format=account,partition,qos`.
- **QoS must match the partition:**

  | Partition | QoS |
  |---|---|
  | `aa100` (A100) | `gpu-normal` (or `gpu-long`) |
  | `atesting_a100` (1 h maximum) | `gpu-testing` |
  | CPU and compile partitions | `compile` / `cpu-normal` |

- **GPU type.** On `aa100`, give it in GRES: `--gres=gpu:a100-40gb:1` or `--gres=gpu:a100_80gb:1`.
- **MIG slices.** When whole GPUs were busy we used slices of the `artxpro6000` partition, e.g. `--partition=artxpro6000 --gres=gpu:rtx_pro_6000_1g.24gb:1`. `REPRODUCE.md` lists the exact options.
- **Check free GPUs:** `sinfo -p <partition> -O "partition,statecompact,nodes,gres:40,gresused:50"`.

## Caveats
- The organizers' starter kit scores dev after every epoch. Choosing an epoch by that score would tune on our test set, so `dico/train.py` and `dico/llm_lora.py` early-stop on the grouped validation split instead.
- Results are appended to `results/log/<who>.jsonl` on the cluster. Copy that file and `results/runs/` back with `scp`.
