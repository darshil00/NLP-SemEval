"""Accuracy-vs-consistency figure from results/log/*.jsonl (R3).

    python -m dico.analysis.figures        # writes paper/figures/acc_vs_cons.{pdf,png}

One point per system (mean over seeds, grouped like make_tables): weighted F1 on x, SoftCons
on y, from argmax decoding, with an arrow to the same system under joint pair decoding. It
shows in one picture how much consistency each model has on its own and what decoding adds.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from dico.analysis.make_tables import load_logs, summarize  # noqa: E402
from dico.data import REPO_ROOT  # noqa: E402

FIG_DIR = REPO_ROOT / "paper" / "figures"
SKIP_MODELS = ("majority",)  # SoftCons 0 by construction; only stretches the axes


def points(agg: pd.DataFrame) -> pd.DataFrame:
    """One row per system with argmax and (if available) joint coordinates."""
    keys = ["exp", "model", "consistency_loss", "train_frac"]
    wide = agg.pivot_table(index=keys, columns="decoding", values=["weighted_f1_mean", "soft_cons_mean"])
    wide.columns = [f"{m.replace('_mean', '')}_{d}" for m, d in wide.columns]
    wide = wide.reset_index()
    return wide[~wide["model"].isin(SKIP_MODELS)]


def label(row: pd.Series) -> str:
    name = row["model"]
    if row["consistency_loss"]:
        name += f" +cons {row['consistency_loss']:g}"
    if row["train_frac"] < 1:
        name += f" ({row['train_frac']:.0%})"
    return name


def plot(pts: pd.DataFrame, out_stem=FIG_DIR / "acc_vs_cons") -> list:
    fig, ax = plt.subplots(figsize=(3.3, 2.8))
    for _, r in pts.iterrows():
        x0, y0 = r.get("weighted_f1_argmax"), r.get("soft_cons_argmax")
        if pd.isna(x0):
            continue
        ax.scatter(x0, y0, s=14, color="#4C72B0", zorder=3)
        ax.annotate(label(r), (x0, y0), fontsize=6, xytext=(3, -8), textcoords="offset points")
        x1, y1 = r.get("weighted_f1_joint"), r.get("soft_cons_joint")
        if not pd.isna(x1):
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                        arrowprops=dict(arrowstyle="->", color="#DD8452", lw=1))
            ax.scatter(x1, y1, s=14, color="#DD8452", marker="s", zorder=3)
    ax.set_xlabel("weighted F1 (dev)")
    ax.set_ylabel("SoftCons (dev)")
    ax.scatter([], [], s=14, color="#4C72B0", label="argmax")
    ax.scatter([], [], s=14, color="#DD8452", marker="s", label="joint")
    ax.legend(fontsize=6, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    paths = [out_stem.with_suffix(s) for s in (".pdf", ".png")]
    for p in paths:
        fig.savefig(p, dpi=200)
    plt.close(fig)
    return paths


def main() -> None:
    logs = load_logs()
    if logs.empty:
        print("no logged results yet")
        return
    pts = points(summarize(logs))
    print(pts.round(3).to_string(index=False))
    for p in plot(pts):
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
