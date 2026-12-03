"""Paired bootstrap confidence intervals for differences between two systems on dev (R3).

    python -m dico.analysis.bootstrap --run results/runs/E0_lexical_lr_s42            # joint vs argmax (E2)
    python -m dico.analysis.bootstrap --a results/runs/<lam0 run> --b results/runs/<lam run>   # B - A

Resampling unit: each reversible pair (both directions together) and each row without a
partner is one unit, so a pair is never split across a resample. Both systems are scored on
the same resample (paired), and we report the mean difference B - A with a percentile 95% CI.

Metrics follow the official scorer (evaluation_functions/metrics.py): item-level weighted F1
over the 4 labels; SoftCons = share of reversible pairs whose two predictions are a
reversible label and its reverse; HardCons = share of pairs with both directions correct. On
the full sample these equal the logged official numbers (tested). Dev labels are used here
only for scoring, never for any modelling decision.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from dico.data import LABEL2ID, LABELS, REPO_ROOT, REV_PERM, load_split, pair_index

NEG = LABEL2ID["NEGATIVE_OTHER"]
METRICS = ("weighted_f1", "soft_cons", "hard_cons")
OUT_CSV = REPO_ROOT / "results" / "analysis" / "bootstrap.csv"


def metrics(pred: np.ndarray, gold: np.ndarray, pairs: np.ndarray) -> dict[str, float]:
    """Official metrics for one prediction vector. pairs: (P, 2) row indices."""
    a, b = pairs[:, 0], pairs[:, 1]
    soft = (pred[a] != NEG) & (pred[b] == REV_PERM[pred[a]])
    hard = (pred[a] == gold[a]) & (pred[b] == gold[b])
    return {
        "weighted_f1": float(f1_score(gold, pred, labels=range(len(LABELS)), average="weighted", zero_division=0)),
        "soft_cons": float(soft.mean()) if len(pairs) else 0.0,
        "hard_cons": float(hard.mean()) if len(pairs) else 0.0,
    }


def units(n_rows: int, pairs: list[tuple[int, int]]) -> list[np.ndarray]:
    """Resampling units: one per reversible pair, one per remaining row."""
    in_pair = {i for p in pairs for i in p}
    return [np.array(p) for p in pairs] + [np.array([i]) for i in range(n_rows) if i not in in_pair]


def paired_bootstrap(pred_a, pred_b, gold, pairs: list[tuple[int, int]], n: int = 1000,
                     seed: int = 0) -> pd.DataFrame:
    """Per metric: value of A and B on the full sample, mean of B - A over resamples, 95% CI."""
    pred_a, pred_b, gold = (np.asarray(x) for x in (pred_a, pred_b, gold))
    us = units(len(gold), pairs)
    is_pair = np.array([len(u) == 2 for u in us])
    full_a = metrics(pred_a, gold, np.asarray(pairs).reshape(-1, 2))
    full_b = metrics(pred_b, gold, np.asarray(pairs).reshape(-1, 2))

    rng = np.random.default_rng(seed)
    diffs = {m: np.empty(n) for m in METRICS}
    for k in range(n):
        pick = rng.integers(0, len(us), size=len(us))
        rows = np.concatenate([us[i] for i in pick])
        # Re-index so resampled pairs point at their positions in `rows`.
        offsets = np.cumsum([0] + [len(us[i]) for i in pick[:-1]])
        sel_pairs = np.stack([offsets[is_pair[pick]], offsets[is_pair[pick]] + 1], axis=1)
        ma = metrics(pred_a[rows], gold[rows], sel_pairs)
        mb = metrics(pred_b[rows], gold[rows], sel_pairs)
        for m in METRICS:
            diffs[m][k] = mb[m] - ma[m]

    return pd.DataFrame([{
        "metric": m, "A": full_a[m], "B": full_b[m], "diff": full_b[m] - full_a[m],
        "boot_mean": float(diffs[m].mean()),
        "ci_low": float(np.percentile(diffs[m], 2.5)), "ci_high": float(np.percentile(diffs[m], 97.5)),
        "p_le_0": float((diffs[m] <= 0).mean()),
    } for m in METRICS])


def read_preds(path: Path, dev: pd.DataFrame) -> np.ndarray:
    pred = pd.read_csv(path, keep_default_na=False).set_index("instance_id")["label"]
    return dev["instance_id"].map(pred).map(LABEL2ID).to_numpy(dtype=int)


def compare(path_a: Path, path_b: Path, n: int = 1000, seed: int = 0) -> pd.DataFrame:
    dev = load_split("dev")
    res = paired_bootstrap(read_preds(path_a, dev), read_preds(path_b, dev), dev["label_id"].to_numpy(),
                           pair_index(dev), n=n, seed=seed)
    res.insert(0, "B_file", f"{path_b.parent.name}/{path_b.name}")
    res.insert(0, "A_file", f"{path_a.parent.name}/{path_a.name}")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="compare <run>/dev.csv (A, argmax) with <run>/dev_joint.csv (B)")
    ap.add_argument("--a", help="run folder or prediction CSV for system A")
    ap.add_argument("--b", help="run folder or prediction CSV for system B")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    def as_csv(p: str) -> Path:
        p = Path(p)
        return p / "dev.csv" if p.is_dir() else p

    if args.run:
        a, b = Path(args.run) / "dev.csv", Path(args.run) / "dev_joint.csv"
    elif args.a and args.b:
        a, b = as_csv(args.a), as_csv(args.b)
    else:
        ap.error("give --run, or both --a and --b")
    res = compare(a, b, n=args.n, seed=args.seed)
    print(res.drop(columns=["A_file", "B_file"]).round(4).to_string(index=False))

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(OUT_CSV) if OUT_CSV.exists() else pd.DataFrame()
    if not old.empty:
        old = old[~((old["A_file"] == res["A_file"][0]) & (old["B_file"] == res["B_file"][0]))]
    pd.concat([old, res]).to_csv(OUT_CSV, index=False)
    print(f"wrote {OUT_CSV}")


if __name__ == "__main__":
    main()
