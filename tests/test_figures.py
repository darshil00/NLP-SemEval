"""Accuracy-vs-consistency figure (dico/analysis/figures.py)."""

import pandas as pd

from dico.analysis.figures import plot, points


def _agg():
    rows = []
    for system, dec, f1, soft in [("E1_enc", "argmax", 0.7, 0.8), ("E1_enc", "joint", 0.71, 0.95),
                                  ("E4_llm", "argmax", 0.6, 0.7), ("E0_majority", "argmax", 0.1, 0.0)]:
        rows.append({"system": system, "decoding": dec, "weighted_f1_mean": f1, "soft_cons_mean": soft})
    return pd.DataFrame(rows)


def test_points_one_row_per_system_without_majority():
    pts = points(_agg()).set_index("system")
    assert sorted(pts.index) == ["E1_enc", "E4_llm"]
    assert pts.loc["E1_enc", "soft_cons_joint"] == 0.95
    assert pd.isna(pts.loc["E4_llm", "soft_cons_joint"])


def test_plot_writes_files(tmp_path):
    paths = plot(points(_agg()), out_stem=tmp_path / "fig")
    assert all(p.exists() and p.stat().st_size > 0 for p in paths)
