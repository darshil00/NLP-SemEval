"""Fine-tune a HF encoder as a cross-encoder on Track 1 (E1, E3, E6, E7).

Owner: Darshil (C1).

Input is `[CLS] text1 [SEP] text2 [SEP]` -> AutoModelForSequenceClassification with 4 labels.
Training uses only the grouped train part; the best epoch is chosen by weighted F1 on the
grouped val part. Dev is never read during training or tuning: it is predicted once, after the
model is fixed, and scored with the official scorer through dico.evaluate.

    python -m dico.train --model microsoft/deberta-v3-base --seed 42 --exp E1
    python -m dico.train --model roberta-base --seed 42 --exp E3 --consistency_loss 0.5
    python -m dico.train --model roberta-base --seed 42 --exp E6 --optuna 12
    python -m dico.train --model roberta-base --seed 42 --exp E7 --train_frac 0.5

Loss with --consistency_loss lam > 0 (batches are built from whole pairs, NEGATIVE_OTHER rows
get CE only):  [sum_rows CE + lam * sum_pairs 1/2 (KL(p_a || p_b[REV_PERM]) + KL(p_b[REV_PERM] || p_a))] / n_rows
which is CE_a + CE_b + lam * symKL per pair, up to the constant 1/n_rows.

Run-output contract: results/runs/<exp_id>/{val_probs.npy, dev_probs.npy, dev.csv, config.json}.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from transformers import (
    AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup,
)

from dico.data import (
    ID2LABEL, LABELS, REV_PERM, RUNS_DIR, grouped_split, load_split, pair_index,
)
from dico.evaluate import TEAM, score_and_log
from dico.predict import encode, get_device, predict_probs, write_contract

REV_PERM_T = torch.as_tensor(REV_PERM)


# ------------------------------------------------------------------ utilities
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_model(name: str, dropout: float | None = 0.1):
    """Model + tokenizer, following starter_kit/src/trainer/helpers/model.py (dropout config,
    pad-token fix)."""
    config = AutoConfig.from_pretrained(name)
    if dropout is not None:
        if hasattr(config, "classifier_dropout"):
            config.classifier_dropout = float(dropout)
        elif hasattr(config, "pooler_dropout") and not hasattr(config, "cls_dropout"):
            config.cls_dropout = float(dropout)  # DeBERTa-v2/v3
        elif hasattr(config, "classifier_dropout_prob"):
            config.classifier_dropout_prob = float(dropout)
        else:
            print("Warning: no classifier dropout attribute in config; dropout has no effect.")
    config.num_labels = len(LABELS)
    config.id2label = dict(ID2LABEL)
    config.label2id = {v: k for k, v in ID2LABEL.items()}
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, config=config)
    if not tokenizer.pad_token:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        model.resize_token_embeddings(len(tokenizer))
        model.config.pad_token_id = tokenizer.pad_token_id
    return model, tokenizer


def sample_pairs(df: pd.DataFrame, frac: float, seed: int) -> pd.DataFrame:
    """Subsample whole `pair_id` groups (so no pair is split). Used for --train_frac."""
    if frac >= 1.0:
        return df
    ids = np.array(sorted(df["pair_id"].unique()))
    rng = np.random.default_rng(seed)
    keep = set(rng.choice(ids, size=max(1, int(round(len(ids) * frac))), replace=False))
    return df[df["pair_id"].isin(keep)].reset_index(drop=True)


# ------------------------------------------------------------------ batching + loss
def make_batches(n_rows: int, pairs: list[tuple[int, int]], batch_size: int, rng: random.Random,
                 paired: bool) -> list[tuple[list[int], list[tuple[int, int]]]]:
    """List of (row indices, pair positions within the batch).

    paired=False: ordinary shuffled batches, no pair positions.
    paired=True: shuffle units (a pair is one unit holding both directions, an unpaired row is
    its own unit) and fill batches with whole units, so a pair is never split across batches.
    The unpaired rows only get CE; being unpaired is never used as a signal (see CLAUDE.md).
    """
    if not paired:
        idx = list(range(n_rows))
        rng.shuffle(idx)
        return [(idx[i:i + batch_size], []) for i in range(0, n_rows, batch_size)]
    in_pair = {i for p in pairs for i in p}
    units = [tuple(p) for p in pairs] + [(i,) for i in range(n_rows) if i not in in_pair]
    rng.shuffle(units)
    batches, rows, pos = [], [], []
    for u in units:
        if rows and len(rows) + len(u) > batch_size:
            batches.append((rows, pos))
            rows, pos = [], []
        if len(u) == 2:
            pos.append((len(rows), len(rows) + 1))
        rows.extend(u)
    if rows:
        batches.append((rows, pos))
    return batches


def consistency_term(logits_a: torch.Tensor, logits_b: torch.Tensor) -> torch.Tensor:
    """Per-pair symmetric KL between p_a and the reversed p_b: shape (n_pairs,).

    1/2 [KL(p_a || p_b[REV_PERM]) + KL(p_b[REV_PERM] || p_a)]; 0 iff p_b[REV_PERM] == p_a.
    """
    logp_a = F.log_softmax(logits_a.float(), dim=-1)
    logp_b = F.log_softmax(logits_b.float(), dim=-1)[:, REV_PERM_T.to(logits_b.device)]
    kl_ab = (logp_a.exp() * (logp_a - logp_b)).sum(-1)
    kl_ba = (logp_b.exp() * (logp_b - logp_a)).sum(-1)
    return 0.5 * (kl_ab + kl_ba)


def batch_loss(logits: torch.Tensor, labels: torch.Tensor, pos: list[tuple[int, int]],
               lam: float) -> torch.Tensor:
    ce = F.cross_entropy(logits.float(), labels, reduction="sum")
    if lam > 0 and pos:
        a = torch.tensor([p[0] for p in pos], device=logits.device)
        b = torch.tensor([p[1] for p in pos], device=logits.device)
        ce = ce + lam * consistency_term(logits[a], logits[b]).sum()
    return ce / len(labels)


# ------------------------------------------------------------------ training
def train_one(model_name: str, tr: pd.DataFrame, val: pd.DataFrame, *, seed: int, lr: float,
              epochs: int, batch_size: int, max_length: int, wd: float, warmup_pcrt: float,
              dropout: float, consistency_loss: float, device, verbose: bool = True) -> dict:
    """Train on `tr`, select the best epoch by weighted F1 on `val`. Returns the best model
    (weights restored), tokenizer, best val F1, best epoch and the per-epoch history."""
    set_seed(seed)
    model, tok = load_model(model_name, dropout)
    model.to(device)
    pairs = pair_index(tr)
    labels_all = torch.as_tensor(tr["label_id"].to_numpy())
    rng = random.Random(seed)
    paired = consistency_loss > 0

    steps_per_epoch = len(make_batches(len(tr), pairs, batch_size, random.Random(0), paired))
    total = steps_per_epoch * epochs
    no_decay = ("bias", "LayerNorm.weight", "layernorm", "layer_norm")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
         "weight_decay": wd},
        {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)],
         "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups, lr=lr)
    sched = get_linear_schedule_with_warmup(opt, int(warmup_pcrt * total), total)
    # native bf16 needs compute capability >= 8 (A100/L40/H200); a T4 would only emulate it, slowly
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8

    best = {"f1": -1.0, "epoch": -1, "state": None}
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for rows, pos in make_batches(len(tr), pairs, batch_size, rng, paired):
            batch = {k: v.to(device) for k, v in encode(tok, tr, rows, max_length).items()}
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(**batch).logits
            loss = batch_loss(logits, labels_all[rows].to(device), pos, consistency_loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            losses.append(loss.item())
        probs = predict_probs(model, tok, val, device, max_length)
        f1 = f1_score(val["label_id"], probs.argmax(1), average="weighted")
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_weighted_f1": float(f1)})
        if verbose:
            print(f"epoch {epoch}/{epochs} loss {np.mean(losses):.4f} val F1w {f1:.4f}", flush=True)
        if f1 > best["f1"]:
            best = {"f1": float(f1), "epoch": epoch,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
    model.load_state_dict(best["state"])
    return {"model": model, "tokenizer": tok, "val_f1": best["f1"], "best_epoch": best["epoch"],
            "history": history}


def free(device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def run_optuna(n_trials: int, args, tr, val, device) -> dict:
    """E6: TPE over lr x epochs x batch size; objective = best-epoch weighted F1 on grouped val."""
    import optuna

    def objective(trial) -> float:
        hp = {
            "lr": trial.suggest_float("lr", 1e-5, 5e-5, log=True),
            "epochs": trial.suggest_int("epochs", 3, 6),
            "batch_size": trial.suggest_categorical("batch_size", [16, 32]),
        }
        res = train_one(args.model, tr, val, seed=args.seed, max_length=args.max_length, wd=args.wd,
                        warmup_pcrt=args.warmup_pcrt, dropout=args.dropout,
                        consistency_loss=args.consistency_loss, device=device, verbose=False, **hp)
        del res["model"]
        free(device)
        print(f"trial {trial.number}: {hp} -> val F1w {res['val_f1']:.4f}", flush=True)
        return res["val_f1"]

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=args.seed))
    study.optimize(objective, n_trials=n_trials)
    print("best trial:", study.best_params, study.best_value)
    return {"best_params": study.best_params, "best_val_f1": study.best_value,
            "trials": [{"params": t.params, "val_f1": t.value} for t in study.trials]}


# ------------------------------------------------------------------ CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF model name or local path")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--exp", default="E1", help="experiment tag for the log, e.g. E1, E3, E6, E7")
    ap.add_argument("--who", default="darshil", choices=TEAM)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_length", type=int, default=64)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--warmup_pcrt", type=float, default=0.06)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--consistency_loss", type=float, default=0.0, help="lambda; 0 = off")
    ap.add_argument("--train_frac", type=float, default=1.0, help="fraction of whole pairs of the train part")
    ap.add_argument("--optuna", type=int, default=0, help="N trials; then retrain with the best params")
    ap.add_argument("--out", default=None, help="default results/runs/<exp>_<model>_s<seed>[...]")
    ap.add_argument("--save_model", action="store_true", help="save the checkpoint to <out>/model")
    ap.add_argument("--val_only", action="store_true", help="skip dev prediction and scoring (tuning)")
    ap.add_argument("--no_log", action="store_true", help="do not append to results/log")
    ap.add_argument("--smoke", type=int, default=0, help="debug: use only N pairs/rows of each split")
    return ap


def run_name(args) -> str:
    short = Path(args.model).name if Path(args.model).exists() else args.model.split("/")[-1]
    name = f"{args.exp}_{short}_s{args.seed}"
    if args.consistency_loss > 0:
        name += f"_cl{args.consistency_loss:g}"
    if args.train_frac < 1:
        name += f"_f{args.train_frac:g}"
    return name


def main(argv: list[str] | None = None) -> dict:
    args = build_parser().parse_args(argv)
    device = get_device()
    set_seed(args.seed)

    tr, val = grouped_split(load_split("train"), val_frac=0.15, seed=42)
    dev = load_split("dev")
    tr = sample_pairs(tr, args.train_frac, args.seed)
    if args.smoke:
        tr, val, dev = (d.head(args.smoke).reset_index(drop=True) for d in (tr, val, dev))
    print(f"device={device} train={len(tr)} val={len(val)} dev={len(dev)}", flush=True)

    hp = {"lr": args.lr, "epochs": args.epochs, "batch_size": args.batch_size}
    optuna_out = None
    if args.optuna:
        optuna_out = run_optuna(args.optuna, args, tr, val, device)
        hp.update(optuna_out["best_params"])

    res = train_one(args.model, tr, val, seed=args.seed, max_length=args.max_length, wd=args.wd,
                    warmup_pcrt=args.warmup_pcrt, dropout=args.dropout,
                    consistency_loss=args.consistency_loss, device=device, **hp)
    model, tok = res["model"], res["tokenizer"]

    out = Path(args.out) if args.out else RUNS_DIR / run_name(args)
    val_probs = predict_probs(model, tok, val, device, args.max_length)
    dev_probs = np.zeros((0, len(LABELS))) if args.val_only else predict_probs(model, tok, dev, device, args.max_length)
    config = {
        "exp": args.exp, "model": args.model, "seed": args.seed, **hp,
        "max_length": args.max_length, "wd": args.wd, "warmup_pcrt": args.warmup_pcrt,
        "dropout": args.dropout, "consistency_loss": args.consistency_loss,
        "train_frac": args.train_frac, "n_train": len(tr), "n_val": len(val),
        "best_epoch": res["best_epoch"], "val_weighted_f1": res["val_f1"],
        "history": res["history"], "optuna": optuna_out, "smoke": args.smoke,
        "device": str(device), "dev_model": "trained on grouped train part only",
    }
    path = write_contract(out, val_probs, dev_probs, dev, config) if not args.val_only else None
    if args.val_only:
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "val_probs.npy", val_probs)
        (out / "config.json").write_text(json.dumps(config, indent=2, default=str) + "\n")
    if args.save_model:
        model.save_pretrained(out / "model")
        tok.save_pretrained(out / "model")

    record = None
    if path is not None and not args.no_log and not args.smoke:
        record = score_and_log(path, who=args.who, exp=args.exp, model=args.model, seed=args.seed,
                               decoding="argmax", config={k: v for k, v in config.items()
                                                          if k not in ("history", "optuna")})
        print(f"{args.exp} {args.model} seed={args.seed} F1w={record['weighted_f1']:.4f} "
              f"SoftCons={record['soft_cons']:.4f} HardCons={record['hard_cons']:.4f}")
    print("run folder:", out)
    return {"out": out, "val_f1": res["val_f1"], "record": record}


if __name__ == "__main__":
    main()
