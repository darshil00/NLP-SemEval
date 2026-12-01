"""Score predictions with the official DiCo-NLI scorer and log the result.

Owner: Aditya (A1.2).

Every number in the paper must come from a line this module writes to
results/log/<who>.jsonl.

CLI:
    python -m dico.evaluate --pred results/runs/E0_majority/dev.csv \
        --who aditya --exp E0 --model majority --seed 0 [--split dev] [--notes "..."]

Python:
    from dico.evaluate import score_and_log
    score_and_log(pred_path, who="darshil", exp="E1", model="roberta-base", seed=42)
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evaluation_functions import score_files

from dico.data import REPO_ROOT, track1_path

LOG_DIR = REPO_ROOT / "results" / "log"
TEAM = ("aditya", "tanay", "darshil")


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def score(pred_path: str | Path, split: str = "dev") -> dict[str, Any]:
    """Run the official scorer against the Track 1 reference file."""
    report = score_files(track1_path(split, "reference"), pred_path)
    return report.to_dict()


def score_and_log(
    pred_path: str | Path,
    *,
    who: str,
    exp: str,
    model: str,
    seed: int | None = None,
    split: str = "dev",
    decoding: str = "argmax",
    config: dict[str, Any] | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Score `pred_path` and append a record to results/log/<who>.jsonl."""
    if who not in TEAM:
        raise ValueError(f"who must be one of {TEAM}")
    full = score(pred_path, split)
    record = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "who": who,
        "exp": exp,
        "model": model,
        "seed": seed,
        "split": split,
        "decoding": decoding,
        "weighted_f1": full["weighted_f1"],
        "soft_cons": full["soft_cons"],
        "hard_cons": full["hard_cons"],
        "macro_f1": full["classification"]["macro_f1"],
        "accuracy": full["classification"]["accuracy"],
        "pred_path": str(Path(pred_path)),
        "git_commit": _git_commit(),
        "config": config or {},
        "notes": notes,
    }
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with (LOG_DIR / f"{who}.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")
    return record


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--who", required=True, choices=TEAM)
    ap.add_argument("--exp", required=True, help="Experiment ID, e.g. E1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--split", default="dev", choices=["train", "dev"])
    ap.add_argument("--decoding", default="argmax")
    ap.add_argument("--notes", default="")
    args = ap.parse_args()
    rec = score_and_log(
        args.pred, who=args.who, exp=args.exp, model=args.model, seed=args.seed,
        split=args.split, decoding=args.decoding, notes=args.notes,
    )
    print(
        f"{rec['exp']} {rec['model']} seed={rec['seed']} [{rec['decoding']}] "
        f"F1w={rec['weighted_f1']:.4f} SoftCons={rec['soft_cons']:.4f} "
        f"HardCons={rec['hard_cons']:.4f}  -> results/log/{rec['who']}.jsonl"
    )


if __name__ == "__main__":
    main()
