"""Pick the best encoders from finished runs by VALIDATION weighted F1 (never dev).

Owner: Darshil (R1).

    python -m dico.pick_best --exp E1 --seed 42 --top 2

Reads results/runs/<exp>_*_s<seed>/config.json (written by dico.train) and prints a table plus
`export BEST1=... BEST2=...` lines for scripts/run_encoders.sh.
"""

from __future__ import annotations

import argparse
import json

from dico.data import RUNS_DIR


def collect(exp: str, seed: int, runs_dir=RUNS_DIR) -> list[dict]:
    rows = []
    for cfg_path in sorted(runs_dir.glob(f"{exp}_*_s{seed}/config.json")):
        cfg = json.loads(cfg_path.read_text())
        if cfg.get("smoke") or cfg.get("val_weighted_f1") is None:
            continue
        if cfg.get("consistency_loss", 0) or cfg.get("train_frac", 1.0) != 1.0:
            continue
        rows.append({"model": cfg["model"], "val_f1": cfg["val_weighted_f1"],
                     "epoch": cfg.get("best_epoch"), "lr": cfg.get("lr"), "run": cfg_path.parent.name})
    return sorted(rows, key=lambda r: r["val_f1"], reverse=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="E1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--top", type=int, default=2)
    args = ap.parse_args()
    rows = collect(args.exp, args.seed)
    if not rows:
        raise SystemExit(f"no finished {args.exp} runs with seed {args.seed} under {RUNS_DIR}")
    print(f"{'model':40s} {'val F1w':>8s} {'best ep':>8s}")
    for r in rows:
        print(f"{r['model']:40s} {r['val_f1']:8.4f} {r['epoch']!s:>8s}")
    print()
    for i, r in enumerate(rows[: args.top], 1):
        print(f"export BEST{i}={r['model']}")


if __name__ == "__main__":
    main()
