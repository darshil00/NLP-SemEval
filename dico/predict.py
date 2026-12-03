"""Run a saved encoder checkpoint on a split and write the run-output contract files.

Owner: Darshil (C1).

Contract (see PLAN.md): results/runs/<exp_id>/{val_probs.npy, dev_probs.npy, dev.csv, config.json}.
Columns follow dico.data.LABELS; rows sum to 1.

CLI (re-create the contract files from a checkpoint saved by `dico.train --save_model`):
    python -m dico.predict --ckpt results/runs/<exp_id>/model --out results/runs/<exp_id>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from dico.data import grouped_split, load_split, write_predictions


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def encode(tokenizer, df: pd.DataFrame, rows, max_length: int) -> dict[str, torch.Tensor]:
    """Cross-encoder input: [CLS] text1 [SEP] text2 [SEP], padded to the longest in the batch."""
    sub = df.iloc[list(rows)]
    return tokenizer(
        sub["text1"].tolist(), sub["text2"].tolist(),
        truncation=True, max_length=max_length, padding=True, return_tensors="pt",
    )


@torch.no_grad()
def predict_probs(model, tokenizer, df: pd.DataFrame, device, max_length: int = 64,
                  batch_size: int = 64) -> np.ndarray:
    """Softmax probabilities (len(df), 4), rows in df order."""
    was_training = model.training
    model.eval()
    out = []
    for start in range(0, len(df), batch_size):
        batch = encode(tokenizer, df, range(start, min(start + batch_size, len(df))), max_length)
        batch = {k: v.to(device) for k, v in batch.items()}
        out.append(torch.softmax(model(**batch).logits.float(), dim=-1).cpu().numpy())
    model.train(was_training)
    return np.concatenate(out) if out else np.zeros((0, 4))


def write_contract(out_dir: Path, val_probs: np.ndarray, dev_probs: np.ndarray, dev: pd.DataFrame,
                   config: dict) -> Path:
    """Write val_probs.npy, dev_probs.npy, dev.csv (argmax) and config.json. Returns dev.csv path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "val_probs.npy", val_probs)
    np.save(out_dir / "dev_probs.npy", dev_probs)
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, default=str) + "\n")
    return write_predictions(dev, dev_probs.argmax(1), out_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="directory saved by dico.train --save_model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_length", type=int, default=None, help="default: value in the run's config.json")
    args = ap.parse_args()

    ckpt = Path(args.ckpt)
    cfg_path = Path(args.out) / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    max_length = args.max_length or cfg.get("max_length", 64)
    device = get_device()
    tok = AutoTokenizer.from_pretrained(ckpt)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt).to(device)
    _, val = grouped_split(load_split("train"), val_frac=0.15, seed=42)
    dev = load_split("dev")
    path = write_contract(
        Path(args.out), predict_probs(model, tok, val, device, max_length),
        predict_probs(model, tok, dev, device, max_length), dev, cfg,
    )
    print("wrote", path)


if __name__ == "__main__":
    main()
