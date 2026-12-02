"""Probability-averaging ensemble (experiment E5).

Owner: Aditya (C3).

Weights are chosen on the grouped validation split only (val_probs.npy of each member,
scored against grouped-val labels). Dev labels are never loaded: dev rows come from
dico.data.load_dev_unlabeled. The chosen weights are applied to dev_probs.npy, and the
result is written as a new run folder (same contract), scored with argmax and with joint
decoding.

    python -m dico.ensemble --name best-encoder+qwen7b-lora --seed 42 \
        --runs results/runs/E1_deberta-v3-large_s42 results/runs/E4_qwen2.5-7b-lora_s42
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import f1_score

from dico.data import RUNS_DIR, load_dev_unlabeled, pair_index, val_part, write_predictions
from dico.decode import decode_run, joint_decode, load_run
from dico.evaluate import score_and_log


def simplex_grid(k: int, step: float = 0.1) -> list[np.ndarray]:
    """All weight vectors of length k with entries in multiples of `step` summing to 1."""
    n = round(1 / step)
    return [np.array(c) / n for c in itertools.product(range(n + 1), repeat=k) if sum(c) == n]


def combine(prob_list: list[np.ndarray], weights: np.ndarray) -> np.ndarray:
    out = sum(w * p for w, p in zip(weights, prob_list))
    return out / out.sum(1, keepdims=True)


def hard_cons(preds: np.ndarray, gold: np.ndarray, pairs: list[tuple[int, int]]) -> float:
    if not pairs:
        return 0.0
    idx = np.asarray(pairs)
    return float(((preds[idx[:, 0]] == gold[idx[:, 0]]) & (preds[idx[:, 1]] == gold[idx[:, 1]])).mean())


def choose_weights(val_probs: list[np.ndarray], val_gold: np.ndarray, val_pairs, select: str = "f1",
                   step: float = 0.1) -> tuple[np.ndarray, float]:
    """Grid-search ensemble weights on the validation split; ties go to the earliest grid point."""
    best_w, best_s = None, -1.0
    for w in simplex_grid(len(val_probs), step):
        probs = combine(val_probs, w)
        if select == "f1":
            s = f1_score(val_gold, probs.argmax(1), average="weighted")
        else:  # "hardcons": weighted toward the consistency goal, after joint decoding
            s = hard_cons(joint_decode(probs, val_pairs), val_gold, val_pairs)
        if s > best_s + 1e-12:
            best_w, best_s = w, s
    return best_w, float(best_s)


def run(runs: list[str], name: str, seed: int | None = None, who: str = "aditya", select: str = "f1",
        step: float = 0.1, log: bool = True) -> dict[str, Any]:
    members = [load_run(r) for r in runs]
    for m in members:
        if m["val_probs"] is None or m["dev_probs"] is None:
            raise FileNotFoundError(f"{m['dir']} needs val_probs.npy and dev_probs.npy")
    val = val_part()
    dev = load_dev_unlabeled()
    for m in members:
        if m["val_probs"].shape != (len(val), 4) or m["dev_probs"].shape != (len(dev), 4):
            raise ValueError(f"{m['dir']}: unexpected shapes {m['val_probs'].shape}, {m['dev_probs'].shape}")

    weights, val_score = choose_weights([m["val_probs"] for m in members], val["label_id"].to_numpy(),
                                        pair_index(val), select=select, step=step)
    out = RUNS_DIR / (f"E5_{name}" + (f"_s{seed}" if seed is not None else ""))
    out.mkdir(parents=True, exist_ok=True)
    val_probs = combine([m["val_probs"] for m in members], weights)
    dev_probs = combine([m["dev_probs"] for m in members], weights)
    np.save(out / "val_probs.npy", val_probs)
    np.save(out / "dev_probs.npy", dev_probs)
    path = write_predictions(dev, dev_probs.argmax(1), out)
    config = {"exp": "E5", "model": name, "seed": seed, "members": [str(Path(r).name) for r in runs],
              "weights": [round(float(w), 3) for w in weights], "select": select, "step": step,
              f"val_{select}": round(val_score, 4)}
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    result: dict[str, Any] = {"dir": out, "config": config}
    if log:
        result["argmax"] = score_and_log(path, who=who, exp="E5", model=name, seed=seed, decoding="argmax",
                                         config=config)
    result["joint"] = decode_run(out, who=who, log=log)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True, help="run folders (results/runs/<exp_id>)")
    ap.add_argument("--name", required=True, help="model label for the log, e.g. deberta-large+qwen7b")
    ap.add_argument("--seed", type=int, default=None, help="seed shared by the members, if any")
    ap.add_argument("--who", default="aditya")
    ap.add_argument("--select", default="f1", choices=["f1", "hardcons"])
    ap.add_argument("--step", type=float, default=0.1)
    ap.add_argument("--no_log", action="store_true")
    args = ap.parse_args()
    res = run(args.runs, args.name, args.seed, args.who, args.select, args.step, log=not args.no_log)
    cfg = res["config"]
    print(f"weights {dict(zip(cfg['members'], cfg['weights']))}  val {args.select} = {cfg[f'val_{args.select}']}")
    for dec in ("argmax", "joint"):
        r = res.get(dec)
        if r and "weighted_f1" in r:
            print(f"  {dec:6s}: F1w {r['weighted_f1']:.4f} Soft {r['soft_cons']:.4f} Hard {r['hard_cons']:.4f}")


if __name__ == "__main__":
    main()
