"""Minimal booktabs LaTeX table writer (avoids pandas' jinja2 dependency)."""

from __future__ import annotations

import pandas as pd

_ESC = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
        "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def escape(text: object) -> str:
    return "".join(_ESC.get(ch, ch) for ch in str(text))


def to_latex(df: pd.DataFrame, index: bool = True, raw_cols: tuple[str, ...] = ()) -> str:
    """booktabs tabular. Cells in `raw_cols` are written unescaped (e.g. $\\pm$)."""
    cols = list(df.columns)
    header = ([escape(df.index.name or "")] if index else []) + [escape(c) for c in cols]
    lines = [r"\begin{tabular}{" + ("l" if index else "") + "r" * len(cols) + "}",
             r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for idx, row in df.iterrows():
        cells = [escape(idx)] if index else []
        cells += [str(row[c]) if c in raw_cols else escape(row[c]) for c in cols]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)
