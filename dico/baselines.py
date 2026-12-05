"""E0 baselines for Track 1: majority, random (label-prior), lexical logistic regression.

    python -m dico.baselines --who aditya            # all baselines, 3 seeds, scored on dev + logged

Protocol (see README.md, experimental-validity rules):
- Models are fit on the grouped train split; hyperparameters (LR's C) are chosen on the
  grouped validation split only. The chosen config is then refit on the full train set and
  scored once on dev (our held-out test set).
- Features are computed per row from (text1, text2) only. Nothing uses pair_id or whether a
  row has a reversed partner (that would leak NEGATIVE_OTHER).

Outputs: results/runs/E0_<name>[_s<seed>]/ with dev.csv and config.json; the lexical LR also
writes val_probs.npy and dev_probs.npy (run-output contract in README.md).
    python -m dico.baselines --no_log                # rewrite run folders without logging
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from dico.data import (  # write_predictions re-exported: dico.llm_lora imports it from here
    ID2LABEL, LABELS, RUNS_DIR, grouped_split, load_split, write_predictions,
)
from dico.evaluate import score_and_log

SEEDS = (42, 43, 44)
C_GRID = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)

_TOKEN = re.compile(r"\w+|[^\w\s]")


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _char_ngrams(text: str, n: int = 3) -> set[str]:
    t = f" {text.lower()} "
    return {t[i : i + n] for i in range(max(len(t) - n + 1, 0))}


def overlap_features(t1: str, t2: str) -> list[float]:
    """Asymmetric lexical features: direction matters for FORWARD vs BACKWARD."""
    a, b = _tokens(t1), _tokens(t2)
    sa, sb = set(a), set(b)
    inter = sa & sb
    ca, cb = _char_ngrams(t1), _char_ngrams(t2)
    cinter = ca & cb
    return [
        len(a),
        len(b),
        len(a) - len(b),
        np.log1p(len(a)) - np.log1p(len(b)),
        len(inter) / max(len(sa), 1),          # share of text1 covered by text2
        len(inter) / max(len(sb), 1),          # share of text2 covered by text1
        len(inter) / max(len(sa | sb), 1),     # Jaccard
        len(sa - sb),                          # extra words in text1
        len(sb - sa),                          # extra words in text2
        float(sa <= sb),                       # text1 words subset of text2
        float(sb <= sa),
        float(t1.lower() in t2.lower()),       # substring containment
        float(t2.lower() in t1.lower()),
        float(t1.lower() == t2.lower()),
        len(cinter) / max(len(ca), 1),
        len(cinter) / max(len(cb), 1),
        len(cinter) / max(len(ca | cb), 1),
    ]


class LexicalLR:
    """TF-IDF of each side (separate vocab slots, so direction is kept) + overlap features."""

    def __init__(self, C: float, seed: int) -> None:
        self.C = C
        self.seed = seed
        self.vec1 = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.vec2 = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(C=C, max_iter=5000, random_state=seed)

    def _dense(self, df: pd.DataFrame) -> np.ndarray:
        return np.array([overlap_features(x, y) for x, y in zip(df["text1"], df["text2"])])

    def fit(self, df: pd.DataFrame) -> "LexicalLR":
        X = hstack([
            self.vec1.fit_transform(df["text1"]),
            self.vec2.fit_transform(df["text2"]),
            csr_matrix(self.scaler.fit_transform(self._dense(df))),
        ]).tocsr()
        self.clf.fit(X, df["label_id"])
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        X = hstack([
            self.vec1.transform(df["text1"]),
            self.vec2.transform(df["text2"]),
            csr_matrix(self.scaler.transform(self._dense(df))),
        ]).tocsr()
        probs = np.zeros((len(df), len(LABELS)))
        probs[:, self.clf.classes_] = self.clf.predict_proba(X)
        return probs


def _save_config(out: Path, config: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")


def run(who: str, log: bool = True) -> list[dict]:
    """Run all E0 baselines. With log=False the run folders are (re)written but nothing is
    appended to results/log (used to regenerate contract files without duplicate log lines)."""
    train = load_split("train")
    dev = load_split("dev")
    tr, val = grouped_split(train, val_frac=0.15, seed=42)
    records = []

    def finish(path: Path, **kw) -> None:
        _save_config(path.parent, {"exp": "E0", **kw})
        if log:
            records.append(score_and_log(path, who=who, exp="E0", **kw))

    # Majority: most frequent train label (FORWARD/BACKWARD tie at 881; ties broken by LABELS order).
    counts = train["label_id"].value_counts()
    top = counts[counts == counts.max()].index.min()
    path = write_predictions(dev, np.full(len(dev), top), RUNS_DIR / "E0_majority")
    finish(path, model="majority", seed=None, config={"label": ID2LABEL[int(top)]})

    # Random: sample from the train label prior.
    prior = np.bincount(train["label_id"], minlength=len(LABELS)) / len(train)
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        preds = rng.choice(len(LABELS), size=len(dev), p=prior)
        path = write_predictions(dev, preds, RUNS_DIR / f"E0_random_s{seed}")
        finish(path, model="random-prior", seed=seed, config={"prior": prior.round(4).tolist()})

    # Lexical LR: choose C on grouped val (weighted F1), refit on full train, score dev.
    val_scores, val_probs = {}, {}
    for C in C_GRID:
        val_probs[C] = LexicalLR(C, seed=42).fit(tr).predict_proba(val)
        val_scores[C] = f1_score(val["label_id"], val_probs[C].argmax(1), average="weighted")
    best_C = max(val_scores, key=val_scores.get)
    print("LR grouped-val weighted F1 by C:", {c: round(s, 4) for c, s in val_scores.items()}, "-> C =", best_C)
    # lbfgs logistic regression is deterministic, so one run (seed only fixes the API arg).
    for seed in SEEDS[:1]:
        out = RUNS_DIR / f"E0_lexical_lr_s{seed}"
        out.mkdir(parents=True, exist_ok=True)
        # val_probs: model fit on the grouped train part (run contract). dev_probs: refit on
        # full train, as originally logged. LR is a baseline, not an ensemble member.
        np.save(out / "val_probs.npy", val_probs[best_C])
        probs = LexicalLR(best_C, seed=seed).fit(train).predict_proba(dev)
        np.save(out / "dev_probs.npy", probs)
        path = write_predictions(dev, probs.argmax(1), out)
        finish(path, model="lexical-lr", seed=seed,
               config={"C": best_C, "val_weighted_f1": round(val_scores[best_C], 4),
                       "dev_model": "refit on full train",
                       "features": "tfidf(text1)+tfidf(text2) word 1-2gram + 17 overlap feats"})
    return records


def main() -> None:
    ap = argparse.ArgumentParser(description="E0 baselines (Track 1)")
    ap.add_argument("--who", default="aditya")
    ap.add_argument("--no_log", action="store_true", help="rewrite run folders without logging")
    args = ap.parse_args()
    recs = run(args.who, log=not args.no_log)
    if recs:
        df = pd.DataFrame(recs)
        summary = df.groupby("model")[["weighted_f1", "soft_cons", "hard_cons"]].agg(["mean", "std"]).round(4)
        print(summary.to_string())


if __name__ == "__main__":
    main()
