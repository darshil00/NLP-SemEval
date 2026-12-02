"""Error analysis for one run (C3). Post-hoc only: it reads dev gold labels to describe
errors, and nothing here feeds back into training, tuning or model selection.

    python -m dico.analysis.errors --run results/runs/E0_lexical_lr_s42 [--decoding joint]

Writes to results/analysis/<run>/ (CSV) and paper/figures/<run>_<decoding>_confusion.png:
- confusion.csv / PNG
- by_overlap.csv: weighted F1 by lexical-overlap bucket (token Jaccard terciles)
- by_length.csv: weighted F1 by total phrase length bucket
- pair_consistency.csv: each reversible pair, argmax vs. joint labels, consistency, correctness
- errors_sample.csv: 32 errors (8 per gold label) stratified by gold label (fixed seed), with an empty
  `category` column for hand labelling
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from dico.baselines import overlap_features
from dico.data import ID2LABEL, LABELS, REPO_ROOT, REV_PERM, load_split, pair_index
from dico.decode import NEG, joint_decode, load_run

ANALYSIS_DIR = REPO_ROOT / "results" / "analysis"
FIG_DIR = REPO_ROOT / "paper" / "figures"
SHORT = ["EQ", "FWD", "BWD", "NEG"]


def bucket_f1(df: pd.DataFrame, col: str) -> pd.DataFrame:
    rows = []
    for b, g in df.groupby(col, observed=True):
        rows.append({col: str(b), "n": len(g), "weighted_f1": round(f1_score(g.gold, g.pred, average="weighted"), 4),
                     "accuracy": round(float((g.gold == g.pred).mean()), 4)})
    return pd.DataFrame(rows)


def plot_confusion(cm: np.ndarray, title: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    norm = cm / cm.sum(1, keepdims=True).clip(min=1)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if norm[i, j] > 0.6 else "black")
    ax.set_xticks(range(4), SHORT)
    ax.set_yticks(range(4), SHORT)
    ax.set_xlabel("predicted")
    ax.set_ylabel("gold")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def analyze(run_dir: str | Path, decoding: str = "joint", n_sample: int = 32, seed: int = 0) -> Path:
    run = load_run(run_dir)
    run_dir = run["dir"]
    if run["dev_probs"] is None:
        raise FileNotFoundError(f"{run_dir} has no dev_probs.npy")
    dev = load_split("dev")
    pairs = pair_index(dev)
    argmax = run["dev_probs"].argmax(1)
    joint = joint_decode(run["dev_probs"], pairs)
    pred = joint if decoding == "joint" else argmax

    feats = np.array([overlap_features(a, b) for a, b in zip(dev.text1, dev.text2)])
    df = pd.DataFrame({
        "instance_id": dev.instance_id, "text1": dev.text1, "text2": dev.text2,
        "gold": dev.label_id.to_numpy(), "pred": pred, "confidence": run["dev_probs"].max(1).round(3),
        "jaccard": feats[:, 6].round(3), "length": (feats[:, 0] + feats[:, 1]).astype(int),
    })
    df["overlap_bucket"] = pd.qcut(df.jaccard.rank(method="first"), 3, labels=["low", "mid", "high"])
    df["length_bucket"] = pd.cut(df.length, [0, 4, 6, 8, 100], labels=["2-4", "5-6", "7-8", "9+"])

    out = ANALYSIS_DIR / run_dir.name / decoding
    out.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(df.gold, df.pred, labels=range(len(LABELS)))
    pd.DataFrame(cm, index=[f"gold_{s}" for s in SHORT], columns=[f"pred_{s}" for s in SHORT]).to_csv(out / "confusion.csv")
    plot_confusion(cm, f"{run_dir.name} ({decoding})", FIG_DIR / f"{run_dir.name}_{decoding}_confusion.png")
    bucket_f1(df, "overlap_bucket").to_csv(out / "by_overlap.csv", index=False)
    bucket_f1(df, "length_bucket").to_csv(out / "by_length.csv", index=False)

    rows = []
    for a, b in pairs:
        ok = lambda p: bool(p[a] != NEG and p[b] == REV_PERM[p[a]])
        rows.append({
            "pair_id": dev.pair_id[a], "text1": dev.text1[a], "text2": dev.text2[a], "gold": ID2LABEL[int(dev.label_id[a])],
            "argmax_a": ID2LABEL[int(argmax[a])], "argmax_b": ID2LABEL[int(argmax[b])],
            "joint_a": ID2LABEL[int(joint[a])], "joint_b": ID2LABEL[int(joint[b])],
            "consistent_argmax": ok(argmax), "consistent_joint": ok(joint),
            "correct_argmax": bool(argmax[a] == dev.label_id[a] and argmax[b] == dev.label_id[b]),
            "correct_joint": bool(joint[a] == dev.label_id[a] and joint[b] == dev.label_id[b]),
        })
    pc = pd.DataFrame(rows)
    pc.to_csv(out / "pair_consistency.csv", index=False)

    errors = df[df.gold != df.pred]
    per_label = max(1, n_sample // len(LABELS))
    sample = pd.concat([g.sample(min(len(g), per_label), random_state=seed)
                        for _, g in errors.groupby("gold")])
    sample = sample.assign(gold=sample.gold.map(ID2LABEL), pred=sample.pred.map(ID2LABEL), category="")
    sample.drop(columns=["overlap_bucket", "length_bucket"]).to_csv(out / "errors_sample.csv", index=False)

    print(f"{run_dir.name} [{decoding}]  errors {len(errors)}/{len(df)}")
    print("confusion (rows gold, cols pred: EQ FWD BWD NEG)\n", cm)
    print("by overlap:\n", bucket_f1(df, "overlap_bucket").to_string(index=False))
    print("by length:\n", bucket_f1(df, "length_bucket").to_string(index=False))
    fixed = int((~pc.consistent_argmax & pc.consistent_joint).sum())
    fixed_correct = int((~pc.consistent_argmax & pc.correct_joint).sum())
    print(f"pairs inconsistent under argmax: {int((~pc.consistent_argmax).sum())}; made consistent by joint: "
          f"{fixed}; of those now fully correct: {fixed_correct}")
    print(f"outputs in {out}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--decoding", default="joint", choices=["argmax", "joint"])
    ap.add_argument("--n_sample", type=int, default=32, help="errors to sample (spread over 4 gold labels)")
    args = ap.parse_args()
    analyze(args.run, args.decoding, args.n_sample)


if __name__ == "__main__":
    main()
