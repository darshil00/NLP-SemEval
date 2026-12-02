"""Joint pair decoding for directional consistency (experiment E2).

Owner: Aditya (C3).

For every reversible pair (a, b) present in the evaluated file, choose one label L for the
pair by maximizing
    log p_a(L) + log p_b(REV(L))
over all 4 labels, then set a = L and b = REV(L). Rows that are not part of a pair keep
their argmax. NEGATIVE_OTHER maps to itself, so a pair can be decoded to NEG/NEG; the
official SoftCons counts such a pair as inconsistent, so it is counted and reported rather
than forbidden (forbidding it would make the decision depend on partner existence).

Properties (tested in tests/test_decode.py):
- a pair whose argmax predictions are already consistent is left unchanged;
- every pair decoded to EQ/FWD/BWD is consistent;
- HardCons can only go up: a pair that is fully correct under argmax is consistent, so it
  is kept.

CLI:
    python -m dico.decode --run results/runs/E0_lexical_lr_s42      # one run
    python -m dico.decode --all                                     # every run not yet decoded
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dico.data import (
    LABEL2ID, LABELS, REPO_ROOT, REV_PERM, RUNS_DIR, load_dev_unlabeled, pair_index, write_predictions,
)
from dico.evaluate import score_and_log

NEG = LABEL2ID["NEGATIVE_OTHER"]
LOG_DIR = REPO_ROOT / "results" / "log"


def joint_decode(probs: np.ndarray, pairs: list[tuple[int, int]], eps: float = 1e-12) -> np.ndarray:
    """Label ids after joint decoding. probs: (N, 4) in dico.data.LABELS order."""
    probs = np.asarray(probs, dtype=float)
    if probs.ndim != 2 or probs.shape[1] != len(LABELS):
        raise ValueError(f"probs must be (N, {len(LABELS)}), got {probs.shape}")
    preds = probs.argmax(1)
    if not pairs:
        return preds
    logp = np.log(np.clip(probs, eps, 1.0))
    idx = np.asarray(pairs)
    a, b = idx[:, 0], idx[:, 1]
    scores = logp[a] + logp[b][:, REV_PERM]           # score[pair, L]
    best = scores.argmax(1)
    preds[a] = best
    preds[b] = REV_PERM[best]
    return preds


def pair_stats(before: np.ndarray, after: np.ndarray, pairs: list[tuple[int, int]]) -> dict[str, int]:
    """Counts used in the paper: how many pairs joint decoding touched, and NEG/NEG pairs."""
    idx = np.asarray(pairs) if pairs else np.zeros((0, 2), dtype=int)
    a, b = idx[:, 0], idx[:, 1]

    def consistent(p):
        return (p[a] != NEG) & (p[b] == REV_PERM[p[a]])

    return {
        "pairs": len(idx),
        "pairs_changed": int(((before[a] != after[a]) | (before[b] != after[b])).sum()),
        "inconsistent_before": int((~consistent(before)).sum()),
        "inconsistent_after": int((~consistent(after)).sum()),
        "neg_neg_after": int(((after[a] == NEG) & (after[b] == NEG)).sum()),
    }


def load_run(run_dir: str | Path) -> dict[str, Any]:
    """Read a run folder written under the run-output contract (PLAN.md)."""
    run_dir = Path(run_dir)
    out: dict[str, Any] = {"dir": run_dir}
    for split in ("val", "dev"):
        p = run_dir / f"{split}_probs.npy"
        out[f"{split}_probs"] = np.load(p) if p.exists() else None
    cfg = run_dir / "config.json"
    out["config"] = json.loads(cfg.read_text()) if cfg.exists() else {}
    return out


def argmax_record(run_dir: Path) -> dict[str, Any] | None:
    """The logged argmax record of this run (any team member's log), to reuse exp/model/seed."""
    found = None
    for log in sorted(LOG_DIR.glob("*.jsonl")):
        for line in log.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("decoding") == "argmax" and Path(rec["pred_path"]).parent.name == run_dir.name:
                found = rec
    return found


def decode_run(run_dir: str | Path, who: str = "aditya", log: bool = True) -> dict[str, Any]:
    """Joint-decode a run's dev_probs.npy, write dev_joint.csv and log it (decoding="joint")."""
    run = load_run(run_dir)
    run_dir = run["dir"]
    if run["dev_probs"] is None:
        raise FileNotFoundError(f"{run_dir} has no dev_probs.npy")
    dev = load_dev_unlabeled()
    if len(run["dev_probs"]) != len(dev):
        raise ValueError(f"{run_dir}: dev_probs has {len(run['dev_probs'])} rows, dev has {len(dev)}")
    pairs = pair_index(dev)
    before = run["dev_probs"].argmax(1)
    after = joint_decode(run["dev_probs"], pairs)
    path = write_predictions(dev, after, run_dir, name="dev_joint.csv")
    stats = pair_stats(before, after, pairs)

    base = argmax_record(run_dir) or {}
    exp = base.get("exp") or run["config"].get("exp") or run_dir.name.split("_")[0]
    model = base.get("model") or run["config"].get("model") or run_dir.name
    seed = base.get("seed", run["config"].get("seed"))
    result: dict[str, Any] = {"run": run_dir.name, "exp": exp, "model": model, "seed": seed, **stats}
    if log:
        rec = score_and_log(path, who=who, exp=exp, model=model, seed=seed, decoding="joint",
                            config={**base.get("config", {}), **stats, "source_run": run_dir.name})
        result.update({k: rec[k] for k in ("weighted_f1", "soft_cons", "hard_cons")})
        if base:
            result["argmax"] = {k: base[k] for k in ("weighted_f1", "soft_cons", "hard_cons")}
    return result


def _print(result: dict[str, Any]) -> None:
    line = (f"{result['run']}: {result['pairs_changed']}/{result['pairs']} pairs changed, "
            f"inconsistent {result['inconsistent_before']} -> {result['inconsistent_after']} "
            f"(NEG/NEG {result['neg_neg_after']})")
    if "weighted_f1" in result:
        fmt = lambda r: f"F1w {r['weighted_f1']:.4f} Soft {r['soft_cons']:.4f} Hard {r['hard_cons']:.4f}"
        line += f"\n  joint : {fmt(result)}"
        if "argmax" in result:
            line += f"\n  argmax: {fmt(result['argmax'])}"
    print(line)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", help="a results/runs/<exp_id> folder")
    g.add_argument("--all", action="store_true", help="every run with dev_probs.npy and no dev_joint.csv")
    ap.add_argument("--who", default="aditya")
    ap.add_argument("--no_log", action="store_true")
    args = ap.parse_args()
    if args.run:
        runs = [Path(args.run)]
    else:
        runs = sorted(p.parent for p in RUNS_DIR.glob("*/dev_probs.npy")
                      if not (p.parent / "dev_joint.csv").exists())
        print(f"{len(runs)} run(s) to decode")
    for run_dir in runs:
        _print(decode_run(run_dir, who=args.who, log=not args.no_log))


if __name__ == "__main__":
    main()
