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
SKIP_SYSTEMS = ("E0_majority", "E0_random")  # near-zero consistency by construction; only stretch the axes


def points(agg: pd.DataFrame) -> pd.DataFrame:
    """One row per system with argmax and (if available) joint coordinates."""
    wide = agg.pivot_table(index="system", columns="decoding", values=["weighted_f1_mean", "soft_cons_mean"])
    wide.columns = [f"{m.replace('_mean', '')}_{d}" for m, d in wide.columns]
    wide = wide.reset_index()
    return wide[~wide["system"].isin(SKIP_SYSTEMS)]


# Short labels for the figure; systems not listed here are not plotted by main().
SHORT_NAMES = {"E0_lexical_lr": "Lexical LR", "E1_bert-base-uncased": "BERT-b", "E1_roberta-base": "RoBERTa-b",
               "E1_ModernBERT-base": "ModernBERT-b", "E6_deberta-v3-large": "DeBERTa-l",
               "E3_deberta-v3-large_cl0.5": "DeBERTa-l +CL", "E4_qwen2.5-7b-lora": "Qwen-7B",
               "E5_deberta-v3-large+deberta-v3-base+qwen7b-lora-cl": "Ens."}
# Label offsets in points (dx, dy), chosen by hand so labels do not overlap.
OFFSETS = {"DeBERTa-l": (-36, -4), "DeBERTa-l +CL": (-50, 4), "Qwen-7B": (2, -10), "Ens.": (4, -6)}


def label(row: pd.Series) -> str:
    return SHORT_NAMES.get(row["system"], row["system"].split("_", 1)[-1])


def plot(pts: pd.DataFrame, out_stem=FIG_DIR / "acc_vs_cons") -> list:
    fig, ax = plt.subplots(figsize=(3.3, 2.8))
    for _, r in pts.iterrows():
        x0, y0 = r.get("weighted_f1_argmax"), r.get("soft_cons_argmax")
        if pd.isna(x0):
            continue
        ax.scatter(x0, y0, s=14, color="#4C72B0", zorder=3)
        ax.annotate(label(r), (x0, y0), fontsize=6, xytext=OFFSETS.get(label(r), (3, -8)), textcoords="offset points")
        x1, y1 = r.get("weighted_f1_joint"), r.get("soft_cons_joint")
        if not pd.isna(x1):
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                        arrowprops=dict(arrowstyle="->", color="#DD8452", lw=1))
            ax.scatter(x1, y1, s=14, color="#DD8452", marker="s", zorder=3)
    ax.set_xlabel("weighted F1 (dev)")
    ax.set_ylabel("SoftCons (dev)")
    ax.scatter([], [], s=14, color="#4C72B0", label="argmax")
    ax.scatter([], [], s=14, color="#DD8452", marker="s", label="joint (oracle)")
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
    pts = pts[pts["system"].isin(SHORT_NAMES)]
    print(pts.round(3).to_string(index=False))
    for p in plot(pts):
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
