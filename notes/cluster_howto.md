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
- Partitions: `aa100` (A100), `ami100` (AMD MI100, needs a ROCm torch build), `atesting_a100` (quick tests, 1 h max).
- Interactive GPU session: `sinteractive --partition=atesting_a100 --qos=gpu-testing --gres=gpu:1 --time=00:30:00`

## Findings (fill in)
- Account / allocation name: ucb-general
- Typical queue wait on aa100:
- A0.1 smoke test result:
- A0.1 bert-base Track 1 dev scores (F1w / SoftCons / HardCons):
- Runtime per epoch:
- Gotchas:
