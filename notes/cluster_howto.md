# CURC Alpine runbook (A0.1, filled in by Aditya while running it)

> Draft. Verify each step on the real cluster and fix whatever differs, so Tanay and Darshil can copy it as is.

## Login
- `ssh <identikey>@login.rc.colorado.edu`, with Duo 2FA
- Do not run anything heavy on login nodes. Use `acompile` for installs.

## Storage
| Path | Use |
|------|-----|
| `$HOME` | small quota; config only |
| `/projects/$USER` | repo clone, conda envs |
| `/scratch/alpine/$USER` | HF cache, model checkpoints, run outputs (purged periodically) |

## One-time environment
```bash
acompile
cd /projects/$USER && git clone https://github.com/darshil00/NLP-SemEval.git && cd NLP-SemEval
bash scripts/curc/setup_env.sh
```

## Running jobs
```bash
sbatch scripts/curc/starter_kit_track1.slurm
squeue -u $USER                 # queue status
sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS
tail -f logs/dico_a01_starter_<jobid>.out
scancel <jobid>
```
- Account: `ucb-general` (default CU Boulder allocation; check yours with `sacctmgr -p show associations user=$USER format=account,partition,qos`).
- **QoS must match the partition**, otherwise sbatch fails with "The aa100 partition accepts the following QoS values...":
  - `aa100` → `--qos=gpu-normal` (or `gpu-long` for long jobs)
  - `atesting_a100` → `--qos=gpu-testing`
  - `acompile` / CPU partitions → `compile` / `cpu-normal`
- **Specify the GPU type in GRES** on `aa100`, otherwise sbatch warns and defaults to 40GB: `--gres=gpu:a100-40gb:1` or `--gres=gpu:a100_80gb:1` (spelled exactly as CURC prints it).
- Partitions: `aa100` (A100), `ami100` (AMD MI100, needs a ROCm torch build), `atesting_a100` (quick tests, 1 h max).
- Interactive GPU session: `sinteractive --partition=atesting_a100 --qos=gpu-testing --gres=gpu:1 --time=00:30:00`

## Findings
- Account / allocation name: ucb-general (QoS available: gpu-normal, gpu-long, gpu-testing, compile, cpu-*)
- Typical queue wait on aa100: (fill in)
- A0.1 job 36691277 (2026-12-01) ran successfully; outputs in `/scratch/alpine/$USER/dico_runs/a01_<jobid>/`.
- A0.1 bert-base-uncased, Track 1 train -> dev (lr 3e-5, bs 32, 3 epochs, max_len 64, seed 42). The starter kit scores dev after every epoch:

  | Epoch | Weighted F1 | SoftCons | HardCons |
  |---|---|---|---|
  | 1 | 0.479 | 0.621 | 0.495 |
  | 2 | 0.614 | 0.773 | 0.632 |
  | 3 | 0.630 | 0.758 | 0.643 |
- Runtime per epoch: (fill in from the log)
- Gotchas:
  - QoS must match the partition (`aa100` needs `gpu-normal`).
  - Give the GRES type (`gpu:a100-40gb:1`).
  - The starter kit evaluates on dev every epoch. That's fine for exploration, but **picking an epoch by dev score is tuning on our test set**. `dico/train.py` (D1.1) must early-stop on the grouped val split instead.
