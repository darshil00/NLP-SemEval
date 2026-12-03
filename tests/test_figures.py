"""Accuracy-vs-consistency figure (dico/analysis/figures.py)."""

import pandas as pd

from dico.analysis.figures import plot, points


def _agg():
    rows = []
    for model, dec, f1, soft in [("enc", "argmax", 0.7, 0.8), ("enc", "joint", 0.71, 0.95),
                                 ("llm", "argmax", 0.6, 0.7), ("majority", "argmax", 0.1, 0.0)]:
        rows.append({"exp": "E1", "model": model, "consistency_loss": 0.0, "train_frac": 1.0, "decoding": dec,
                     "weighted_f1_mean": f1, "soft_cons_mean": soft})
    return pd.DataFrame(rows)


def test_points_one_row_per_system_without_majority():
    pts = points(_agg()).set_index("model")
    assert sorted(pts.index) == ["enc", "llm"]
    assert pts.loc["enc", "soft_cons_joint"] == 0.95
    assert pd.isna(pts.loc["llm", "soft_cons_joint"])


def test_plot_writes_files(tmp_path):
    paths = plot(points(_agg()), out_stem=tmp_path / "fig")
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)
