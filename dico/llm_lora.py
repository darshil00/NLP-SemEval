"""Open-LLM member: Qwen2.5 as a 4-way classifier (experiment E4 + prompt ablation).

Owner: Tanay (C2).

    # Fine-tune with LoRA (best epoch chosen on the grouped val split)
    python -m dico.llm_lora --mode lora --model Qwen/Qwen2.5-1.5B --seed 42
    # Ask the instruct model directly, with k labelled examples in the prompt
    python -m dico.llm_lora --mode prompt --model Qwen/Qwen2.5-1.5B-Instruct \
        --shots 4 --prompt_variant names_defs --seed 42
    # Tuning: --val_only never loads dev and logs nothing
    python -m dico.llm_lora --mode lora --lr 1e-4 --val_only
    # LoRA + consistency loss (lambda chosen on val), same loss as dico.train (E3)
    python -m dico.llm_lora --mode lora --model Qwen/Qwen2.5-7B --lr 1e-4 --consistency_loss 0.5

Outputs follow the run contract in PLAN.md: val_probs.npy, dev_probs.npy, dev.csv and
config.json in results/runs/<exp_id>/, then one line in results/log/<who>.jsonl.

Rules kept here: rows are classified one at a time from (text1, text2), so pair_id and
"has a partner" are never used; few-shot examples come only from the grouped train part;
dev is loaded only after training and model selection are finished. The consistency loss
uses pairs of the *training* part only (both directions in one batch); at prediction time
every row is still classified on its own.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import f1_score
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from dico.baselines import write_predictions
from dico.data import ID2LABEL, LABEL2ID, LABELS, REPO_ROOT, grouped_split, load_split, pair_index
from dico.evaluate import score_and_log
from dico.train import batch_loss, make_batches

RUNS_DIR = REPO_ROOT / "results" / "runs"

# ---------------------------------------------------------------- prompt text

# One answer word per label, in LABELS order. Each must be ONE token ("Backward" is two
# tokens in Qwen2.5, hence "Reverse").
ANSWER_WORDS: dict[str, tuple[str, ...]] = {
    "names": ("Equal", "Forward", "Reverse", "Other"),
    "letters": ("A", "B", "C", "D"),
}
LABEL_NAMES = ("equivalence", "forward entailment", "backward entailment", "negative or other")
DEFINITIONS = (
    "the two phrases mean the same thing",
    "phrase 1 entails phrase 2 (phrase 1 is more specific), but not the other way round",
    "phrase 2 entails phrase 1 (phrase 2 is more specific), but not the other way round",
    "none of the above (unrelated, contradictory or only loosely related)",
)
PROMPT_VARIANTS = ("names_defs", "names_nodefs", "letters_defs", "letters_nodefs")


def answer_words(variant: str) -> tuple[str, ...]:
    return ANSWER_WORDS[variant.split("_")[0]]


def answer_token_ids(tokenizer, variant: str) -> list[int]:
    """Token id of each answer word, in LABELS order; fails unless single and distinct."""
    ids = []
    for word in answer_words(variant):
        toks = tokenizer.encode(word, add_special_tokens=False)
        if len(toks) != 1:
            raise ValueError(f"Answer word {word!r} is {len(toks)} tokens; it must be one")
        ids.append(toks[0])
    if len(set(ids)) != len(ids):
        raise ValueError(f"Answer words share a token: {ids}")
    return ids


def instruction(variant: str) -> str:
    with_defs = variant.endswith("_defs")
    lines = ["Decide how the meaning of phrase 1 relates to the meaning of phrase 2.", "Options:"]
    for word, name, definition in zip(answer_words(variant), LABEL_NAMES, DEFINITIONS):
        lines.append(f"{word}: {name} - {definition}" if with_defs else f"{word}: {name}")
    lines.append("Answer with exactly one of: " + ", ".join(answer_words(variant)) + ".")
    return "\n".join(lines)


def pair_text(text1: str, text2: str) -> str:
    return f"Phrase 1: {text1}\nPhrase 2: {text2}"


def build_messages(row, shots: pd.DataFrame, variant: str) -> list[dict[str, str]]:
    """Chat: instruction, then each example as a user/assistant turn, then the question."""
    words = answer_words(variant)
    msgs = [{"role": "system", "content": instruction(variant)}]
    for s in shots.itertuples():
        msgs.append({"role": "user", "content": pair_text(s.text1, s.text2)})
        msgs.append({"role": "assistant", "content": words[s.label_id]})
    msgs.append({"role": "user", "content": pair_text(row.text1, row.text2)})
    return msgs


def select_shots(train_part: pd.DataFrame, k: int, seed: int) -> pd.DataFrame:
    """k label-balanced examples, fixed by seed, with no two rows from the same pair."""
    if k % len(LABELS):
        raise ValueError(f"--shots must be a multiple of {len(LABELS)}")
    rng = np.random.default_rng(seed)
    chosen: list[int] = []
    used_pairs: set[str] = set()
    for label_id in range(len(LABELS)):
        idx = train_part.index[train_part["label_id"] == label_id].to_numpy().copy()
        rng.shuffle(idx)
        taken = 0
        for i in idx:
            if taken == k // len(LABELS):
                break
            pid = train_part.at[i, "pair_id"]
            if pid not in used_pairs:
                used_pairs.add(pid)
                chosen.append(i)
                taken += 1
    rng.shuffle(chosen)  # so the label order in the prompt is not fixed
    return train_part.loc[chosen]


# -------------------------------------------------------------------- helpers

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def pick_dtype(name: str, device: torch.device, mode: str) -> torch.dtype:
    if name != "auto":
        return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[name]
    if device.type == "cuda":
        return torch.bfloat16
    # On a Mac, half precision saves memory for prompting; training stays in full precision.
    return torch.float16 if device.type == "mps" and mode == "prompt" else torch.float32


def load_tokenizer(name: str, padding_side: str):
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = padding_side
    return tok


def weighted_f1(y_true, probs: np.ndarray) -> float:
    return float(f1_score(y_true, probs.argmax(1), average="weighted"))


def to_probs(logits: torch.Tensor) -> np.ndarray:
    return torch.softmax(logits.detach().float().cpu().double(), dim=-1).numpy()


def check_probs(probs: np.ndarray, n: int) -> None:
    if probs.shape != (n, len(LABELS)) or not np.isfinite(probs).all():
        raise ValueError(f"Bad probabilities: shape {probs.shape}, finite={np.isfinite(probs).all()}")
    if not np.allclose(probs.sum(1), 1.0, atol=1e-6):
        raise ValueError("Probability rows do not sum to 1")


# --------------------------------------------------------------- LoRA classifier

def encode(tokenizer, df: pd.DataFrame, max_length: int) -> list[list[int]]:
    texts = [pair_text(a, b) + "\nRelation:" for a, b in zip(df["text1"], df["text2"])]
    return tokenizer(texts, truncation=True, max_length=max_length)["input_ids"]


def make_batch(seqs: list[list[int]], pad_id: int, device) -> dict[str, torch.Tensor]:
    width = max(map(len, seqs))
    ids = torch.full((len(seqs), width), pad_id)
    mask = torch.zeros((len(seqs), width), dtype=torch.long)
    for r, s in enumerate(seqs):  # right padding
        ids[r, : len(s)] = torch.tensor(s)
        mask[r, : len(s)] = 1
    return {"input_ids": ids.to(device), "attention_mask": mask.to(device)}


def build_lora_model(args, tokenizer, device, dtype):
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID, dtype=dtype
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        task_type=TaskType.SEQ_CLS, r=args.lora_r, lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout, target_modules=args.target_modules.split(","),
    ))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()  # keep trained weights in full precision for stable updates
    model.print_trainable_parameters()
    return model.to(device)


def lora_predict(model, seqs, pad_id, device, dtype, batch_size) -> np.ndarray:
    model.eval()
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))  # similar lengths together
    out = np.zeros((len(seqs), len(LABELS)))
    with torch.no_grad():
        for s in range(0, len(order), batch_size):
            rows = order[s : s + batch_size]
            with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
                logits = model(**make_batch([seqs[i] for i in rows], pad_id, device)).logits
            out[rows] = to_probs(logits)
    return out


def run_lora(args, tr, val, device, dtype):
    """Train; return (val_probs, predict_fn, info) for the best epoch by val weighted F1."""
    tok = load_tokenizer(args.model, "right")
    model = build_lora_model(args, tok, device, dtype)
    pad = tok.pad_token_id
    tr_x, val_x = encode(tok, tr, args.max_length), encode(tok, val, args.max_length)
    tr_y = torch.tensor(tr["label_id"].to_numpy())
    lam = args.consistency_loss
    # lam > 0: batches hold whole training pairs (dico.train.make_batches) so the loss can compare
    # the two directions. lam == 0 keeps the original shuffling, so earlier runs reproduce exactly.
    pairs = pair_index(tr.reset_index(drop=True)) if lam > 0 else []
    pair_rng = random.Random(args.seed)

    def epoch_batches(rng):
        if lam > 0:
            return make_batches(len(tr_x), pairs, args.batch_size, pair_rng, paired=True)
        order = rng.permutation(len(tr_x))
        return [(order[s : s + args.batch_size], []) for s in range(0, len(order), args.batch_size)]

    params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    opt = torch.optim.AdamW(params.values(), lr=args.lr, weight_decay=args.weight_decay)
    steps = (len(make_batches(len(tr_x), pairs, args.batch_size, random.Random(0), paired=True))
             if lam > 0 else math.ceil(len(tr_x) / args.batch_size))
    total = steps * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * total), total)
    rng = np.random.default_rng(args.seed)

    best: dict[str, Any] = {"f1": -1.0}
    history = []
    for epoch in range(1, args.epochs + 1):
        t0, losses = time.time(), []
        model.train()
        for rows, pos in epoch_batches(rng):
            with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
                logits = model(**make_batch([tr_x[i] for i in rows], pad, device)).logits
            if lam > 0:
                loss = batch_loss(logits, tr_y[rows].to(device), pos, lam)
            else:
                loss = F.cross_entropy(logits.float(), tr_y[rows].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params.values(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            losses.append(loss.item())
        probs = lora_predict(model, val_x, pad, device, dtype, args.eval_batch_size)
        f1 = weighted_f1(val["label_id"], probs)
        history.append({"epoch": epoch, "loss": round(float(np.mean(losses)), 4),
                        "val_weighted_f1": round(f1, 4), "seconds": round(time.time() - t0, 1)})
        print(history[-1], flush=True)
        if f1 > best["f1"]:
            best = {"f1": f1, "epoch": epoch, "probs": probs,
                    "state": {n: p.detach().cpu().clone() for n, p in params.items()}}

    with torch.no_grad():  # go back to the best epoch
        for n, p in params.items():
            p.copy_(best["state"][n].to(p.device))
    if args.save_adapter:
        model.save_pretrained(args.out / "adapter")

    def predict(df):
        return lora_predict(model, encode(tok, df, args.max_length), pad, device, dtype,
                            args.eval_batch_size)

    return best["probs"], predict, {"best_epoch": best["epoch"], "history": history}


# -------------------------------------------------------------------- prompting

def run_prompt(args, tr, val, device, dtype):
    """No training: compare next-token scores of the four answer words."""
    tok = load_tokenizer(args.model, "left")  # so the last position is always the answer slot
    word_ids = answer_token_ids(tok, args.prompt_variant)
    shots = select_shots(tr, args.shots, args.seed)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()

    def predict(df):
        prompts = [tok.apply_chat_template(build_messages(r, shots, args.prompt_variant),
                                           tokenize=False, add_generation_prompt=True)
                   for r in df.itertuples()]
        out = np.zeros((len(df), len(LABELS)))
        with torch.no_grad():
            for s in range(0, len(prompts), args.eval_batch_size):
                # No truncation: cutting a prompt would drop instructions or the question.
                enc = tok(prompts[s : s + args.eval_batch_size], return_tensors="pt", padding=True,
                          add_special_tokens=False)
                logits = model(input_ids=enc["input_ids"].to(device),
                               attention_mask=enc["attention_mask"].to(device),
                               logits_to_keep=1).logits[:, -1, :]
                out[s : s + args.eval_batch_size] = to_probs(logits[:, word_ids])
        return out

    info = {"shot_ids": shots["instance_id"].tolist(), "answer_words": answer_words(args.prompt_variant),
            "example_prompt": tok.apply_chat_template(
                build_messages(next(val.itertuples()), shots, args.prompt_variant),
                tokenize=False, add_generation_prompt=True)}
    return predict(val), predict, info


# -------------------------------------------------------------------------- run

def model_label(args) -> str:
    """Unique name per configuration, so make_tables never mixes two settings."""
    name = Path(args.model).name.lower()
    if args.mode == "lora":
        return f"{name}-lora" + (f"-cl{args.consistency_loss:g}" if args.consistency_loss > 0 else "")
    return f"{name}-prompt-{args.prompt_variant}-k{args.shots}"


def run(args) -> dict[str, Any]:
    set_seed(args.seed)
    device = pick_device()
    dtype = pick_dtype(args.dtype, device, args.mode)
    label = model_label(args)
    args.out = Path(args.out) if args.out else RUNS_DIR / f"E4_{label}_s{args.seed}"
    args.out.mkdir(parents=True, exist_ok=True)
    tr, val = grouped_split(load_split("train"), val_frac=0.15, seed=42)
    print(f"{label} seed={args.seed} device={device} dtype={dtype} train={len(tr)} val={len(val)}", flush=True)

    t0 = time.time()
    val_probs, predict, info = (run_lora if args.mode == "lora" else run_prompt)(args, tr, val, device, dtype)
    check_probs(val_probs, len(val))
    np.save(args.out / "val_probs.npy", val_probs)
    shared = ("mode", "model", "seed", "eval_batch_size")
    keys = shared + (("lr", "epochs", "batch_size", "weight_decay", "warmup", "max_length", "lora_r",
                      "lora_alpha", "lora_dropout", "target_modules", "grad_checkpointing",
                      "consistency_loss")
                     if args.mode == "lora" else ("shots", "prompt_variant"))
    config = {k: getattr(args, k) for k in keys}
    config.update(info, train_frac=1.0, consistency_loss=args.consistency_loss if args.mode == "lora" else 0.0,
                  device=str(device), dtype=str(dtype),
                  val_weighted_f1=round(weighted_f1(val["label_id"], val_probs), 4),
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12])
    record: dict[str, Any] = {}
    if not args.val_only:
        # Everything is fixed by now; this is the first time dev is read.
        dev = load_split("dev")
        dev_probs = predict(dev)
        check_probs(dev_probs, len(dev))
        np.save(args.out / "dev_probs.npy", dev_probs)
        path = write_predictions(dev, dev_probs.argmax(1), args.out)
    config["seconds"] = round(time.time() - t0, 1)
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"val weighted F1 = {config['val_weighted_f1']:.4f}", flush=True)
    if not args.val_only:
        log_config = {k: v for k, v in config.items() if k not in ("example_prompt", "history")}
        record = score_and_log(path, who=args.who, exp="E4", model=label, seed=args.seed,
                               decoding="argmax", config=log_config, notes=args.notes)
        print(f"dev F1w={record['weighted_f1']:.4f} SoftCons={record['soft_cons']:.4f} "
              f"HardCons={record['hard_cons']:.4f}  -> results/log/{args.who}.jsonl")
    return {"config": config, "record": record}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["lora", "prompt"])
    ap.add_argument("--model", default=None, help="default: Qwen2.5-1.5B (lora) or its Instruct version (prompt)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--who", default="tanay")
    ap.add_argument("--out", default=None, help="default: results/runs/E4_<model>_s<seed>")
    ap.add_argument("--notes", default="")
    ap.add_argument("--val_only", action="store_true", help="tuning: skip dev and logging")
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--eval_batch_size", type=int, default=32)
    g = ap.add_argument_group("lora")
    g.add_argument("--lr", type=float, default=2e-4)
    g.add_argument("--epochs", type=int, default=5)
    g.add_argument("--batch_size", type=int, default=16)
    g.add_argument("--weight_decay", type=float, default=0.01)
    g.add_argument("--warmup", type=float, default=0.06)
    g.add_argument("--max_length", type=int, default=96)
    g.add_argument("--lora_r", type=int, default=16)
    g.add_argument("--lora_alpha", type=int, default=32)
    g.add_argument("--lora_dropout", type=float, default=0.05)
    g.add_argument("--target_modules", default="q_proj,k_proj,v_proj,o_proj")
    g.add_argument("--grad_checkpointing", action="store_true")
    g.add_argument("--save_adapter", action="store_true")
    g.add_argument("--consistency_loss", type=float, default=0.0,
                   help="lambda for the symmetric-KL pair term (as in dico.train, E3); 0 = off")
    g = ap.add_argument_group("prompt")
    g.add_argument("--shots", type=int, default=0)
    g.add_argument("--prompt_variant", default="names_defs", choices=PROMPT_VARIANTS)
    return ap


def parse_args(argv=None) -> argparse.Namespace:
    args = build_parser().parse_args(argv)
    if args.model is None:
        args.model = "Qwen/Qwen2.5-1.5B" + ("-Instruct" if args.mode == "prompt" else "")
    if args.consistency_loss < 0:
        raise SystemExit("--consistency_loss must be >= 0")
    if args.mode == "prompt" and args.consistency_loss > 0:
        raise SystemExit("--consistency_loss applies to --mode lora only")
    return args


if __name__ == "__main__":
    run(parse_args())
