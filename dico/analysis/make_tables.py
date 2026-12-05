"""Paper tables generated from results/log/*.jsonl (C3/R3). Never hand-type numbers.

    python -m dico.analysis.make_tables     # prints every system, writes paper/tables/*.tex

A *system* is a run folder name without its seed (``E6_deberta-v3-large_s43`` ->
``E6_deberta-v3-large``; ``E7_deberta-v3-large_s42_f0.25`` -> ``E7_deberta-v3-large_f0.25``).
Grouping by folder name keeps the argmax lines written by each producer and the joint lines
written by dico.decode together, even when their ``model`` fields differ. If the same
prediction file was logged more than once, only the latest line counts. Each metric is the
mean ± sd over seeds.

Tables written to paper/tables/:
- main.tex      curated systems: argmax F1w/Soft/Hard, plus SoftCons/HardCons of the joint
                decoding oracle (it uses the pair link, which the task rules forbid in a
                submission, so it is an analysis column, not a system)
- prompts.tex   prompt ablation: variant x shots, for Qwen2.5-1.5B/7B-Instruct
- conloss.tex   consistency loss off/on, for every model that has both arms
- curve.tex     learning curve (DeBERTa-v3-large, 25/50/100% of the pairs)
- bootstrap.tex paired-bootstrap differences (from results/analysis/bootstrap.csv)
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from dico.data import REPO_ROOT

LOG_DIR = REPO_ROOT / "results" / "log"
TABLE_DIR = REPO_ROOT / "paper" / "tables"
BOOT_CSV = REPO_ROOT / "results" / "analysis" / "bootstrap.csv"
METRICS = ("weighted_f1", "soft_cons", "hard_cons")
SHORT = {"weighted_f1": "F1w", "soft_cons": "Soft", "hard_cons": "Hard"}

# Main table: (system id, display name). Group breaks are drawn between blocks.
# PROMPT_BEST is resolved at run time to the 7B prompt setting with the best mean val F1.
PROMPT_BEST = "<best-prompt-7b>"
MAIN_BLOCKS: list[list[tuple[str, str]]] = [
    [("E0_majority", "Majority class"), ("E0_random", "Random (label prior)"),
     ("E0_lexical_lr", "Lexical LR")],
    [("E1_bert-base-uncased", "BERT-base"), ("E1_roberta-base", "RoBERTa-base"),
     ("E1_roberta-large", "RoBERTa-large"), ("E1_ModernBERT-base", "ModernBERT-base"),
     ("E1_deberta-v3-base", "DeBERTa-v3-base"), ("E1_deberta-v3-large", "DeBERTa-v3-large")],
    [("E6_deberta-v3-base", "DeBERTa-v3-base, tuned"), ("E6_deberta-v3-large", "DeBERTa-v3-large, tuned"),
     ("E3_deberta-v3-large_cl0.5", "\\quad + consistency loss")],
    [(PROMPT_BEST, "Qwen2.5-7B-Instruct, prompted"),
     ("E4_qwen2.5-1.5b-lora", "Qwen2.5-1.5B, LoRA"), ("E4_qwen2.5-1.5b-lora-cl0.5", "\\quad + consistency loss"),
     ("E4_qwen2.5-7b-lora", "Qwen2.5-7B, LoRA"), ("E4_qwen2.5-7b-lora-cl0.5", "\\quad + consistency loss")],
    [("E5_deberta-v3-large+deberta-v3-base", "Ens.: DeBERTa large + base"),
     ("E5_deberta-v3-large+qwen7b-lora-cl", "Ens.: DeBERTa-large + Qwen-7B"),
     ("E5_deberta-v3-large+deberta-v3-base+qwen7b-lora-cl", "Ens.: DeBERTa large + base + Qwen-7B")],
]
CONLOSS_PAIRS = [("E6_deberta-v3-large", "E3_deberta-v3-large_cl0.5", "DeBERTa-v3-large (tuned)"),
                 ("E4_qwen2.5-1.5b-lora", "E4_qwen2.5-1.5b-lora-cl0.5", "Qwen2.5-1.5B LoRA"),
                 ("E4_qwen2.5-7b-lora", "E4_qwen2.5-7b-lora-cl0.5", "Qwen2.5-7B LoRA")]
CURVE = [("E7_deberta-v3-large_f0.25", "25\\%"), ("E7_deberta-v3-large_f0.5", "50\\%"),
         ("E6_deberta-v3-large", "100\\%")]
PROMPT_RE = re.compile(r"E4_qwen2\.5-(?P<size>[\d.]+b)-instruct-prompt-(?P<variant>\w+?)-k(?P<k>\d+)$")
SEED_RE = re.compile(r"_s\d+(?=_|$)")


def system_id(run: str) -> str:
    """Run folder name without its seed (folders without a seed keep their name)."""
    return SEED_RE.sub("", run)


def load_logs(log_dir: Path = LOG_DIR) -> pd.DataFrame:
    rows = []
    for path in sorted(log_dir.glob("*.jsonl")):
        for line in path.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df = df[df["split"] == "dev"].copy()
    df["run"] = df["pred_path"].map(lambda p: Path(p).parent.name)
    df = df.sort_values("time").drop_duplicates(["run", "decoding"], keep="last")
    df["system"] = df["run"].map(system_id)
    cfg = df["config"].map(lambda c: c if isinstance(c, dict) else {})
    df["val_weighted_f1"] = cfg.map(lambda c: c.get("val_weighted_f1", np.nan))
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (system, decoding) with mean/std/count of each metric and of val F1."""
    agg = df.groupby(["system", "decoding"])[list(METRICS) + ["val_weighted_f1"]].agg(["mean", "std", "count"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    agg = agg.reset_index()
    agg["n"] = agg["weighted_f1_count"]
    agg["exp"] = agg["system"].str.split("_").str[0]
    return agg


def fmt(mean: float, sd: float, n: int, latex: bool) -> str:
    if mean is None or np.isnan(mean):
        return "--" if latex else "–"
    if n < 2 or np.isnan(sd):
        return f"{mean:.3f}"
    return f"${mean:.3f}_{{\\pm {sd:.3f}}}$" if latex else f"{mean:.3f} ± {sd:.3f}"


def cell(agg: pd.DataFrame, system: str, decoding: str, metric: str, latex: bool = True) -> str:
    r = agg[(agg["system"] == system) & (agg["decoding"] == decoding)]
    if r.empty:
        return "--" if latex else "–"
    r = r.iloc[0]
    return fmt(r[f"{metric}_mean"], r[f"{metric}_std"], int(r["n"]), latex)


def best_prompt(agg: pd.DataFrame, size: str = "7b") -> str | None:
    """Prompt system of the given size with the best mean *validation* F1 (never dev)."""
    rows = agg[(agg["decoding"] == "argmax") & agg["system"].str.match(PROMPT_RE)]
    rows = rows[rows["system"].map(lambda s: PROMPT_RE.match(s).group("size") == size)]
    rows = rows.dropna(subset=["val_weighted_f1_mean"])
    if rows.empty:
        return None
    return rows.sort_values("val_weighted_f1_mean", ascending=False).iloc[0]["system"]


def _tabular(spec: str, header: list[str], body: list[str], top: str = "") -> str:
    return "\n".join([f"\\begin{{tabular}}{{{spec}}}", "\\toprule"] + ([top] if top else [])
                     + [" & ".join(header) + r" \\", "\\midrule"] + body + ["\\bottomrule", "\\end{tabular}", ""])


def main_table(agg: pd.DataFrame) -> str:
    bp = best_prompt(agg)
    body = []
    for i, block in enumerate(MAIN_BLOCKS):
        if i:
            body.append("\\midrule")
        for sys_, name in block:
            if sys_ == PROMPT_BEST:
                if bp is None:
                    continue
                m = PROMPT_RE.match(bp)
                sys_, name = bp, f"{name} ({m.group('variant').replace('_', ', ')}, $k{{=}}{m.group('k')}$)"
            if agg[agg["system"] == sys_].empty:
                continue
            cells = [cell(agg, sys_, "argmax", m) for m in METRICS]
            cells += [cell(agg, sys_, "joint", m) for m in ("soft_cons", "hard_cons")]
            body.append(" & ".join([name] + cells) + r" \\")
    top = r" & \multicolumn{3}{c}{argmax (system)} & \multicolumn{2}{c}{joint (oracle)} \\ \cmidrule(lr){2-4}\cmidrule(lr){5-6}"
    return _tabular("lrrrrr", ["", "F1w", "Soft", "Hard", "Soft", "Hard"], body, top)


def prompt_table(agg: pd.DataFrame) -> str:
    rows = {}
    for sys_ in agg["system"].unique():
        m = PROMPT_RE.match(sys_)
        if m:
            rows.setdefault((m.group("variant"), int(m.group("k"))), {})[m.group("size")] = sys_
    body = []
    for (variant, k) in sorted(rows):
        cells = [variant.replace("_", r"\_"), str(k)]
        for size in ("1.5b", "7b"):
            s = rows[(variant, k)].get(size)
            cells += [cell(agg, s, "argmax", m) if s else "--" for m in ("weighted_f1", "soft_cons")]
        body.append(" & ".join(cells) + r" \\")
    top = r" & & \multicolumn{2}{c}{1.5B-Instruct} & \multicolumn{2}{c}{7B-Instruct} \\ \cmidrule(lr){3-4}\cmidrule(lr){5-6}"
    return _tabular("lrrrrr", ["Prompt", "$k$", "F1w", "Soft", "F1w", "Soft"], body, top)


def conloss_table(agg: pd.DataFrame) -> str:
    body = []
    for off, on, name in CONLOSS_PAIRS:
        for sys_, lam in ((off, "0"), (on, "0.5")):
            body.append(" & ".join([name if lam == "0" else "", lam] + [cell(agg, sys_, "argmax", m) for m in METRICS])
                        + r" \\")
    return _tabular("lrrrr", ["Model", r"$\lambda$", "F1w", "Soft", "Hard"], body)


def curve_table(agg: pd.DataFrame) -> str:
    body = [" & ".join([frac] + [cell(agg, s, "argmax", m) for m in METRICS]) + r" \\" for s, frac in CURVE]
    return _tabular("lrrr", ["Train pairs", "F1w", "Soft", "Hard"], body)


def bootstrap_summary(boot: pd.DataFrame) -> pd.DataFrame:
    """Per comparison and metric: mean difference over seeds and number of seeds whose 95% CI excludes 0."""
    b = boot.copy()
    b["A"] = b["A_file"].map(lambda p: system_id(Path(p).parent.name if p.endswith(".csv") else Path(p).name))
    b["B"] = b["B_file"].map(lambda p: system_id(Path(p).parent.name if p.endswith(".csv") else Path(p).name))
    b["B_dec"] = b["B_file"].map(lambda p: "joint" if p.endswith("_joint.csv") else "argmax")
    b["pos"] = b["ci_low"] > 0
    b["neg"] = b["ci_high"] < 0
    g = b.groupby(["A", "B", "B_dec", "metric"]).agg(diff=("diff", "mean"), n=("diff", "size"),
                                                      pos=("pos", "sum"), neg=("neg", "sum"))
    return g.reset_index()


BOOT_ROWS = [("E6_deberta-v3-large", "E3_deberta-v3-large_cl0.5", "argmax", "Cons.\\ loss, DeBERTa-v3-large"),
             ("E4_qwen2.5-1.5b-lora", "E4_qwen2.5-1.5b-lora-cl0.5", "argmax", "Cons.\\ loss, Qwen-1.5B"),
             ("E4_qwen2.5-7b-lora", "E4_qwen2.5-7b-lora-cl0.5", "argmax", "Cons.\\ loss, Qwen-7B"),
             ("E6_deberta-v3-large", "E5_deberta-v3-large+deberta-v3-base+qwen7b-lora-cl", "argmax",
              "Ensemble vs.\\ DeBERTa-large"),
             ("E4_qwen2.5-7b-lora-cl0.5", "E5_deberta-v3-large+deberta-v3-base+qwen7b-lora-cl", "argmax",
              "Ensemble vs.\\ Qwen-7B + CL"),
             ("E5_deberta-v3-large+deberta-v3-base+qwen7b-lora-cl", "E5_deberta-v3-large+deberta-v3-base+qwen7b-lora-cl",
              "joint", "Joint oracle vs.\\ argmax, ensemble"),
             ("E0_lexical_lr", "E0_lexical_lr", "joint", "Joint oracle vs.\\ argmax, lexical LR")]


def bootstrap_table(summary: pd.DataFrame) -> str:
    body = []
    for a, b, dec, name in BOOT_ROWS:
        cells = [name]
        for m in METRICS:
            r = summary[(summary["A"] == a) & (summary["B"] == b) & (summary["B_dec"] == dec) & (summary["metric"] == m)]
            if r.empty:
                cells.append("--")
                continue
            r = r.iloc[0]
            sig = int(r["pos"]) if r["diff"] >= 0 else int(r["neg"])
            cells.append(f"${r['diff']:+.3f}$ ({sig}/{int(r['n'])})")
        body.append(" & ".join(cells) + r" \\")
    return _tabular("lrrr", ["B $-$ A", "$\\Delta$F1w", "$\\Delta$Soft", "$\\Delta$Hard"], body)


def overview(agg: pd.DataFrame) -> pd.DataFrame:
    """Plain-text table of every system (for the terminal and notes, not the paper)."""
    out = []
    for sys_, g in agg.groupby("system"):
        row = {"system": sys_, "n": int(g["n"].max())}
        for dec in ("argmax", "joint"):
            for m in METRICS:
                row[f"{dec} {SHORT[m]}"] = cell(agg, sys_, dec, m, latex=False)
        out.append(row)
    return pd.DataFrame(out).set_index("system")


def main() -> None:
    logs = load_logs()
    if logs.empty:
        print("no logged results yet")
        return
    agg = summarize(logs)
    pd.set_option("display.width", 250)
    print(overview(agg).to_string())
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    tables = {"main": main_table(agg), "prompts": prompt_table(agg), "conloss": conloss_table(agg),
              "curve": curve_table(agg)}
    if BOOT_CSV.exists():
        tables["bootstrap"] = bootstrap_table(bootstrap_summary(pd.read_csv(BOOT_CSV)))
    for name, tex in tables.items():
        (TABLE_DIR / f"{name}.tex").write_text(tex)
        print(f"wrote {TABLE_DIR / (name + '.tex')}")
    print(f"best 7B prompt by val F1: {best_prompt(agg)}")


if __name__ == "__main__":
    main()
