"""Dataset statistics for the paper's Task and Data section (C3).

    python -m dico.analysis.data_stats          # prints a table, writes paper/tables/data_stats.tex

The singleton count is reported as a dataset observation only; it is never used as a feature.
"""

from __future__ import annotations

import pandas as pd

from dico.analysis.latex import to_latex
from dico.data import LABELS, REPO_ROOT, grouped_split, load_split

TABLE_DIR = REPO_ROOT / "paper" / "tables"
SHORT = {"EQUIVALENCE": "EQ", "FORWARD_ENTAILMENT": "FWD", "BACKWARD_ENTAILMENT": "BWD", "NEGATIVE_OTHER": "NEG"}


def split_stats(df: pd.DataFrame) -> dict:
    sizes = df["pair_id"].map(df["pair_id"].value_counts())
    n_tok = lambda col: df[col].str.split().str.len()
    neg = df["label"] == "NEGATIVE_OTHER"
    row = {"rows": len(df), "pair_ids": df["pair_id"].nunique(), "reversible_pairs": int((sizes == 2).sum() // 2)}
    row.update({SHORT[l]: int((df["label"] == l).sum()) for l in LABELS})
    row.update({
        "len_text1": round(n_tok("text1").mean(), 2),
        "len_text2": round(n_tok("text2").mean(), 2),
        "neg_singletons": f"{int((neg & (sizes == 1)).sum())}/{int(neg.sum())}",
        "non_neg_singletons": int((~neg & (sizes == 1)).sum()),
    })
    return row


def main() -> None:
    train = load_split("train")
    tr, val = grouped_split(train, val_frac=0.15, seed=42)
    stats = pd.DataFrame({"train (all)": split_stats(train), "train part": split_stats(tr),
                          "val part": split_stats(val), "dev (test)": split_stats(load_split("dev"))})
    print(stats.to_string())

    lengths = pd.concat([load_split("train"), load_split("dev")])
    by_label = lengths.groupby("label")[["text1", "text2"]].agg(lambda s: s.str.split().str.len().mean()).round(2)
    print("\nMean tokens per phrase by label (train + dev):\n" + by_label.to_string())

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    keep = ["rows", "reversible_pairs", "EQ", "FWD", "BWD", "NEG", "len_text1", "len_text2"]
    tex = stats.loc[keep].rename(index={"reversible_pairs": "reversible pairs", "len_text1": "mean len text1",
                                        "len_text2": "mean len text2"})
    (TABLE_DIR / "data_stats.tex").write_text(to_latex(tex))
    print(f"\nwrote {TABLE_DIR / 'data_stats.tex'}")


if __name__ == "__main__":
    main()
