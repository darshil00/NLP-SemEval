"""Tests for dico.llm_lora. They run offline on a tiny random Qwen2 model, except the real-tokenizer check,
which is skipped when the Qwen tokenizer cannot be loaded."""

import json

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoTokenizer, PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from dico import llm_lora
from dico.data import LABEL2ID, LABELS, grouped_split, load_split

TEMPLATE = ("{% for m in messages %}{{ m['role'] + ' : ' + m['content'] + '\n' }}{% endfor %}"
            "{% if add_generation_prompt %}{{ 'assistant :' }}{% endif %}")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """Folder with a randomly initialised 2-layer Qwen2 and a word-level tokenizer."""
    out = tmp_path_factory.mktemp("tiny_qwen2")
    words = [w for v in llm_lora.ANSWER_WORDS.values() for w in v]
    words += ["Phrase", "Relation", ":", "1", "2", "system", "user", "assistant", "the", "in"]
    vocab = {w: i for i, w in enumerate(["<unk>", "<pad>"] + words)}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", pad_token="<pad>", eos_token="<pad>")
    tok.chat_template = TEMPLATE
    tok.save_pretrained(out)
    torch.manual_seed(0)
    Qwen2ForCausalLM(Qwen2Config(
        vocab_size=len(vocab), hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, pad_token_id=1, eos_token_id=1, bos_token_id=1,
    )).save_pretrained(out)
    return str(out)


@pytest.fixture
def small(monkeypatch, tmp_path):
    """Few rows, no writes outside tmp_path, and a list of what was loaded and logged."""
    calls = {"loaded": [], "logged": []}
    tr, val = grouped_split(load_split("train"))
    tr, val = tr.head(32).reset_index(drop=True), val.head(12).reset_index(drop=True)

    def fake_load(split):
        calls["loaded"].append(split)
        return load_split(split).head(10)

    def fake_log(path, **kw):
        calls["logged"].append((path, kw))
        return {"weighted_f1": 0.0, "soft_cons": 0.0, "hard_cons": 0.0}

    monkeypatch.setattr(llm_lora, "load_split", fake_load)
    monkeypatch.setattr(llm_lora, "grouped_split", lambda *a, **k: (tr, val))
    monkeypatch.setattr(llm_lora, "score_and_log", fake_log)
    monkeypatch.setattr(llm_lora, "RUNS_DIR", tmp_path)
    monkeypatch.setattr(llm_lora, "pick_device", lambda: torch.device("cpu"))
    return calls


def args_for(tiny, mode, *extra):
    return llm_lora.parse_args(["--mode", mode, "--model", tiny, "--eval_batch_size", "4", *extra])


def test_label_tables_follow_label_order():
    assert LABELS == ("EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER")
    assert len(llm_lora.DEFINITIONS) == len(llm_lora.LABEL_NAMES) == 4
    assert "phrase 1 entails phrase 2" in llm_lora.DEFINITIONS[LABEL2ID["FORWARD_ENTAILMENT"]]
    assert "phrase 2 entails phrase 1" in llm_lora.DEFINITIONS[LABEL2ID["BACKWARD_ENTAILMENT"]]


@pytest.mark.parametrize("variant", llm_lora.PROMPT_VARIANTS)
def test_variants_toggle_definitions(variant):
    text = llm_lora.instruction(variant)
    assert (llm_lora.DEFINITIONS[0] in text) == variant.endswith("_defs")


@pytest.mark.parametrize("variant", llm_lora.PROMPT_VARIANTS)
def test_answer_words_are_single_distinct_qwen_tokens(variant):
    try:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
    except Exception:
        pytest.skip("Qwen tokenizer not available offline")
    assert len(set(llm_lora.answer_token_ids(tok, variant))) == 4


def test_multi_token_answer_word_is_rejected(tiny, monkeypatch):
    tok = AutoTokenizer.from_pretrained(tiny)
    monkeypatch.setitem(llm_lora.ANSWER_WORDS, "names", ("Equal", "Forward", "the in", "Other"))
    with pytest.raises(ValueError):
        llm_lora.answer_token_ids(tok, "names_defs")


@pytest.mark.parametrize("k", [0, 4, 8])
def test_shots_are_balanced_seeded_and_only_from_train_part(k):
    tr, val = grouped_split(load_split("train"))
    shots = llm_lora.select_shots(tr, k, seed=42)
    assert len(shots) == k
    assert (np.bincount(shots["label_id"], minlength=4) == k // 4).all()
    assert shots["pair_id"].is_unique
    assert set(shots["instance_id"]) <= set(tr["instance_id"])
    assert not set(shots["pair_id"]) & (set(val["pair_id"]) | set(load_split("dev")["pair_id"]))
    assert shots.equals(llm_lora.select_shots(tr, k, seed=42))
    if k:
        assert not shots.equals(llm_lora.select_shots(tr, k, seed=43))


def test_shots_must_be_balanced():
    tr, _ = grouped_split(load_split("train"))
    with pytest.raises(ValueError):
        llm_lora.select_shots(tr, 3, seed=42)


@pytest.mark.parametrize("mode,extra", [
    ("lora", ["--epochs", "2", "--lora_r", "2"]),
    ("lora", ["--epochs", "1", "--lora_r", "2", "--grad_checkpointing"]),
    ("prompt", ["--shots", "4"]),
    ("prompt", ["--shots", "0", "--prompt_variant", "letters_nodefs"]),
])
def test_run_writes_the_contract(tiny, small, mode, extra):
    args = args_for(tiny, mode, *extra)
    llm_lora.run(args)
    for name, n in (("val_probs.npy", 12), ("dev_probs.npy", 10)):
        p = np.load(args.out / name)
        assert p.shape == (n, 4)
        np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-6)
    dev_probs = np.load(args.out / "dev_probs.npy")
    lines = (args.out / "dev.csv").read_text().splitlines()
    assert lines[0] == "instance_id,label"
    assert [ln.rsplit(",", 1)[1] for ln in lines[1:]] == [LABELS[i] for i in dev_probs.argmax(1)]
    cfg = json.loads((args.out / "config.json").read_text())
    assert cfg["seed"] == 42 and cfg["mode"] == mode
    assert len(small["logged"]) == 1 and small["logged"][0][1]["decoding"] == "argmax"


@pytest.mark.parametrize("mode", ["lora", "prompt"])
def test_val_only_never_touches_dev(tiny, small, mode):
    args = args_for(tiny, mode, "--val_only", "--epochs", "1", "--lora_r", "2")
    llm_lora.run(args)
    assert small["loaded"] == ["train"] and not small["logged"]
    assert not (args.out / "dev_probs.npy").exists()


def test_lora_dev_predictions_use_the_best_epoch(tiny, small):
    """After training, predicting val again must reproduce the saved best-epoch val_probs."""
    args = args_for(tiny, "lora", "--epochs", "3", "--lora_r", "2", "--lr", "0.05")
    args.out = llm_lora.RUNS_DIR
    llm_lora.set_seed(0)
    tr, val = llm_lora.grouped_split(None)
    probs, predict, info = llm_lora.run_lora(args, tr, val, torch.device("cpu"), torch.float32)
    assert 1 <= info["best_epoch"] <= 3
    np.testing.assert_allclose(predict(val), probs, atol=1e-5)


def test_lora_prediction_does_not_depend_on_batch_size(tiny, small):
    """Padding must not change a row's answer."""
    args = args_for(tiny, "lora", "--epochs", "1", "--lora_r", "2")
    args.out = llm_lora.RUNS_DIR
    tr, val = llm_lora.grouped_split(None)
    _, predict, _ = llm_lora.run_lora(args, tr, val, torch.device("cpu"), torch.float32)
    args.eval_batch_size = 12
    a = predict(val)
    args.eval_batch_size = 1
    np.testing.assert_allclose(a, predict(val), atol=1e-5)


# ------------------------------------------------------------------ consistency loss

def test_small_training_part_contains_pairs(small):
    """The consistency tests below are only meaningful if the training rows hold whole pairs."""
    from dico.data import pair_index
    tr, _ = llm_lora.grouped_split(None)
    assert len(pair_index(tr)) > 0


def test_lora_consistency_loss_is_recorded_in_name_config_and_log(tiny, small):
    args = args_for(tiny, "lora", "--epochs", "1", "--lora_r", "2", "--consistency_loss", "0.5")
    llm_lora.run(args)
    assert args.out.name.endswith("-lora-cl0.5_s42")
    cfg = json.loads((args.out / "config.json").read_text())
    assert cfg["consistency_loss"] == 0.5
    (_, kw), = small["logged"]
    assert kw["model"].endswith("-lora-cl0.5") and kw["config"]["consistency_loss"] == 0.5


def test_lora_without_consistency_loss_keeps_its_name(tiny, small):
    args = args_for(tiny, "lora", "--epochs", "1", "--lora_r", "2")
    llm_lora.run(args)
    assert args.out.name.endswith("-lora_s42")
    assert json.loads((args.out / "config.json").read_text())["consistency_loss"] == 0.0


def test_lora_consistency_loss_is_deterministic(tiny, small):
    args = args_for(tiny, "lora", "--epochs", "2", "--lora_r", "2", "--consistency_loss", "1")
    args.out = llm_lora.RUNS_DIR
    tr, val = llm_lora.grouped_split(None)
    runs = []
    for _ in range(2):
        llm_lora.set_seed(args.seed)
        probs, _, info = llm_lora.run_lora(args, tr, val, torch.device("cpu"), torch.float32)
        runs.append((probs, info["best_epoch"]))
    np.testing.assert_allclose(runs[0][0], runs[1][0], atol=1e-6)
    assert runs[0][1] == runs[1][1]


def test_consistency_loss_changes_training(tiny, small):
    """lambda > 0 must actually change what is learned (paired batches + KL term)."""
    tr, val = llm_lora.grouped_split(None)
    out = []
    for lam in ("0", "5"):
        args = args_for(tiny, "lora", "--epochs", "1", "--lora_r", "2", "--lr", "0.05",
                        "--consistency_loss", lam)
        args.out = llm_lora.RUNS_DIR
        llm_lora.set_seed(args.seed)
        out.append(llm_lora.run_lora(args, tr, val, torch.device("cpu"), torch.float32)[0])
    assert not np.allclose(out[0], out[1], atol=1e-6)


@pytest.mark.parametrize("extra", [["--mode", "prompt", "--consistency_loss", "0.5"],
                                   ["--mode", "lora", "--consistency_loss", "-1"]])
def test_bad_consistency_loss_flags_are_rejected(extra):
    with pytest.raises(SystemExit):
        llm_lora.parse_args(extra)
