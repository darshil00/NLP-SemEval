"""Paper tables generated from results/log/*.jsonl (C3). Never hand-type numbers.

    python -m dico.analysis.make_tables           # prints the tables, writes paper/tables/{main,ablation}.tex

Rows are grouped by (exp, model, consistency_loss, train_frac) and each metric is reported
as mean ± sd over seeds, separately for argmax and joint decoding. If the same prediction
file was logged twice, only the latest line counts.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from dico.analysis.latex import to_latex
from dico.data import REPO_ROOT

LOG_DIR = REPO_ROOT / "results" / "log"
TABLE_DIR = REPO_ROOT / "paper" / "tables"
METRICS = ("weighted_f1", "soft_cons", "hard_cons")
SHORT = {"weighted_f1": "F1w", "soft_cons": "Soft", "hard_cons": "Hard"}
MAIN_EXPS = ("E0", "E1", "E4", "E5")
EXP_ORDER = {e: i for i, e in enumerate(("E0", "E1", "E6", "E3", "E7", "E4", "E5"))}


def load_logs(log_dir: Path = LOG_DIR) -> pd.DataFrame:
    rows = []
    for path in sorted(log_dir.glob("*.jsonl")):
        for line in path.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df = df[df["split"] == "dev"]
    df["run"] = df["pred_path"].map(lambda p: Path(p).parent.name)
    df = df.sort_values("time").drop_duplicates(["run", "decoding"], keep="last")
    cfg = df["config"].map(lambda c: c if isinstance(c, dict) else {})
    df["consistency_loss"] = cfg.map(lambda c: float(c.get("consistency_loss", 0.0) or 0.0))
    df["train_frac"] = cfg.map(lambda c: float(c.get("train_frac", 1.0) or 1.0))
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["exp", "model", "consistency_loss", "train_frac", "decoding"]
    agg = df.groupby(keys)[list(METRICS)].agg(["mean", "std", "count"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg = agg.reset_index()
    agg["n"] = agg["weighted_f1_count"]
    return agg


def fmt(mean: float, sd: float, n: int, latex: bool) -> str:
    if np.isnan(mean):
        return "--" if latex else "–"
    if n < 2 or np.isnan(sd):
        return f"{mean:.3f}"
    return f"${mean:.3f}_{{\\pm {sd:.3f}}}$" if latex else f"{mean:.3f} ± {sd:.3f}"


def wide(agg: pd.DataFrame, latex: bool) -> pd.DataFrame:
    """One row per system; columns = decoding × metric."""
    out = []
    for (exp, model, lam, frac), g in agg.groupby(["exp", "model", "consistency_loss", "train_frac"]):
        name = model + (f" + cons. loss {lam:g}" if lam else "") + (f" ({frac:.0%} train)" if frac < 1 else "")
        row = {"exp": exp, "system": name, "n": int(g["n"].max())}
        for dec in ("argmax", "joint"):
            r = g[g["decoding"] == dec]
            for m in METRICS:
                row[f"{dec} {SHORT[m]}"] = (fmt(r[f"{m}_mean"].iloc[0], r[f"{m}_std"].iloc[0], int(r["n"].iloc[0]),
                                                latex) if len(r) else ("--" if latex else "–"))
        out.append(row)
    if not out:
        return pd.DataFrame()
    df = pd.DataFrame(out)
    df["_o"] = df["exp"].map(lambda e: EXP_ORDER.get(e, 99))
    return df.sort_values(["_o", "system"]).drop(columns="_o").set_index("system")


def main() -> None:
    logs = load_logs()
    if logs.empty:
        print("no logged results yet")
        return
    agg = summarize(logs)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    for name, sel in (("main", agg["exp"].isin(MAIN_EXPS)), ("ablation", ~agg["exp"].isin(MAIN_EXPS))):
        part = agg[sel]
        if part.empty:
            continue
        md = wide(part, latex=False)
        print(f"\n## {name}\n{md.to_string()}")
        tex = wide(part, latex=True)
        raw = tuple(c for c in tex.columns if c not in ("exp", "n"))
        (TABLE_DIR / f"{name}.tex").write_text(to_latex(tex, raw_cols=raw))
        print(f"wrote {TABLE_DIR / (name + '.tex')}")


if __name__ == "__main__":
    main()
