"""Track 1 data loading, label algebra, and leakage-free splitting.

Owner: Aditya (A1.1).

Usage:
    from dico.data import load_split, grouped_split, pair_index
    train = load_split("train")                  # pandas DataFrame
    tr, val = grouped_split(train, val_frac=0.15, seed=42)
    dev = load_split("dev")                      # held-out TEST set; never tune on it
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "final_data"

LABELS: tuple[str, ...] = (
    "EQUIVALENCE",
    "FORWARD_ENTAILMENT",
    "BACKWARD_ENTAILMENT",
    "NEGATIVE_OTHER",
)
LABEL2ID: dict[str, int] = {label: i for i, label in enumerate(LABELS)}
ID2LABEL: dict[int, str] = {i: label for label, i in LABEL2ID.items()}

# Reversal operator. NEGATIVE_OTHER is mapped to itself so that a permutation
# over all 4 classes exists (used by the consistency loss and the joint decoder);
# the official SoftCons/HardCons metrics only score reversible gold pairs.
REV: dict[str, str] = {
    "EQUIVALENCE": "EQUIVALENCE",
    "FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT",
    "BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT",
    "NEGATIVE_OTHER": "NEGATIVE_OTHER",
}
# REV_PERM[i] = id of the reversed label of class i; p_rev = p[:, REV_PERM]
REV_PERM: np.ndarray = np.array([LABEL2ID[REV[label]] for label in LABELS])


def track1_path(split: str, kind: str = "participant_labeled") -> Path:
    """Path to an official Track 1 file.

    split: "train" or "dev". kind: "participant_labeled", "reference" or
    "submission_template".
    """
    if split not in {"train", "dev"}:
        raise ValueError(f"Unknown split: {split}")
    return DATA_DIR / split / f"dico_nli_{split}_track1_{kind}.csv"


def load_split(split: str, kind: str = "participant_labeled") -> pd.DataFrame:
    """Load a Track 1 split. Adds `label_id` when labels are present."""
    df = pd.read_csv(track1_path(split, kind), keep_default_na=False)
    for col in ("text1", "text2"):
        if col in df.columns:
            df[col] = df[col].astype(str).str.split().str.join(" ")
    if "label" in df.columns:
        df["label_id"] = df["label"].map(LABEL2ID)
        if df["label_id"].isna().any():
            raise ValueError("Unknown label in data")
        df["label_id"] = df["label_id"].astype(int)
    return df


def grouped_split(
    df: pd.DataFrame, val_frac: float = 0.15, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split train into (train, val) by `pair_id`, so both directions of a pair
    always land in the same side. Roughly stratified by the pair's label
    (label of the `__original` row, or the single row).
    """
    pair_label = (
        df.sort_values("instance_id")  # "__flipped" < "__original"; take the last
        .groupby("pair_id")["label"]
        .last()
    )
    rng = np.random.default_rng(seed)
    val_pairs: set[str] = set()
    for _, pairs in pair_label.groupby(pair_label):
        ids = pairs.index.to_numpy().copy()
        rng.shuffle(ids)
        n_val = int(round(len(ids) * val_frac))
        val_pairs.update(ids[:n_val])
    is_val = df["pair_id"].isin(val_pairs)
    return df[~is_val].reset_index(drop=True), df[is_val].reset_index(drop=True)


def direction(instance_id: str) -> str:
    """Return "original" or "flipped" from an instance id."""
    return instance_id.rsplit("__", 1)[-1]


def pair_index(df: pd.DataFrame) -> list[tuple[int, int]]:
    """Row-index pairs (original_row, flipped_row) for pair_ids with both
    directions present. Rows without a partner are simply not returned.

    NOTE: never use "row has no partner" as a feature or decision rule; it leaks
    NEGATIVE_OTHER (see CLAUDE.md).
    """
    out: list[tuple[int, int]] = []
    for _, group in df.groupby("pair_id"):
        if len(group) != 2:
            continue
        dirs = {direction(iid): idx for idx, iid in zip(group.index, group["instance_id"])}
        if set(dirs) == {"original", "flipped"}:
            out.append((dirs["original"], dirs["flipped"]))
    return out


# ---------------------------------------------------------------- run folders
RUNS_DIR = REPO_ROOT / "results" / "runs"


def load_dev_unlabeled() -> pd.DataFrame:
    """Dev rows with the label columns removed. Decoding and ensembling use this, so they
    cannot read dev labels even by accident."""
    return load_split("dev").drop(columns=["label", "label_id"])


def val_part() -> pd.DataFrame:
    """The grouped validation part of train (rows in val_probs.npy order)."""
    return grouped_split(load_split("train"), val_frac=0.15, seed=42)[1]


def write_predictions(df: pd.DataFrame, label_ids, out_dir: Path, name: str = "dev.csv") -> Path:
    """Write a submission CSV (instance_id,label) to out_dir/name."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    pd.DataFrame(
        {"instance_id": df["instance_id"].to_numpy(), "label": [ID2LABEL[int(i)] for i in label_ids]}
    ).to_csv(path, index=False)
    return path
