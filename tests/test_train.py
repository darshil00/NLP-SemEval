"""Tests for dico.train: consistency term, paired batching, and a tiny offline end-to-end run."""

import json
import random

import numpy as np
import pytest
import torch
from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

from dico.data import REV_PERM, grouped_split, load_split, pair_index
from dico.train import batch_loss, consistency_term, main, make_batches, sample_pairs


def test_consistency_zero_when_reversed_matches():
    torch.manual_seed(0)
    la = torch.randn(6, 4)
    # make p_b[REV_PERM] == p_a: logits_b[:, REV_PERM] = la  (REV_PERM is an involution)
    lb = la[:, REV_PERM]
    assert torch.allclose(consistency_term(la, lb), torch.zeros(6), atol=1e-6)


def test_consistency_positive_otherwise_and_symmetric():
    torch.manual_seed(1)
    la, lb = torch.randn(6, 4), torch.randn(6, 4)
    c = consistency_term(la, lb)
    assert (c > 0).all()
    # symmetric in swapping the two directions
    assert torch.allclose(c, consistency_term(lb, la), atol=1e-6)


def test_batch_loss_lambda_adds_term():
    torch.manual_seed(2)
    logits, labels = torch.randn(4, 4), torch.tensor([0, 1, 2, 3])
    pos = [(0, 1)]
    base = batch_loss(logits, labels, pos, 0.0)
    assert batch_loss(logits, labels, pos, 1.0) > base
    assert torch.isclose(batch_loss(logits, labels, [], 5.0), base)  # no pairs -> CE only


def test_paired_batches_never_split_a_pair():
    tr, _ = grouped_split(load_split("train"))
    pairs = pair_index(tr)
    for bs in (8, 32):
        batches = make_batches(len(tr), pairs, bs, random.Random(0), paired=True)
        seen = [r for rows, _ in batches for r in rows]
        assert sorted(seen) == list(range(len(tr)))  # every row exactly once
        where = {r: i for i, (rows, _) in enumerate(batches) for r in rows}
        assert all(where[a] == where[b] for a, b in pairs)
        for rows, pos in batches:
            assert len(rows) <= bs
            for pa, pb in pos:  # positions point at the two directions of one pair
                assert (rows[pa], rows[pb]) in set(pairs)


def test_sample_pairs_keeps_whole_pairs():
    tr, _ = grouped_split(load_split("train"))
    sub = sample_pairs(tr, 0.25, seed=1)
    assert 0 < len(sub) < len(tr)
    counts = tr.groupby("pair_id").size()
    assert (sub.groupby("pair_id").size() == counts.loc[sub["pair_id"].unique()]).all()


@pytest.fixture()
def tiny_model(tmp_path):
    words = "the a cat dog man woman runs walks fast slowly big small is are not and on in".split()
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + words
    vf = tmp_path / "vocab.txt"
    vf.write_text("\n".join(vocab))
    tok = BertTokenizerFast(str(vf))
    cfg = BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1,
                     num_attention_heads=2, intermediate_size=32, max_position_embeddings=64, num_labels=4)
    d = tmp_path / "tiny"
    BertForSequenceClassification(cfg).save_pretrained(d)
    tok.save_pretrained(d)
    return str(d)


@pytest.mark.parametrize("lam", [0.0, 0.5])
def test_smoke_run_writes_contract(tiny_model, tmp_path, lam):
    out = tmp_path / f"run{lam}"
    main(["--model", tiny_model, "--epochs", "1", "--batch_size", "8", "--smoke", "32",
          "--consistency_loss", str(lam), "--out", str(out), "--no_log", "--save_model"])
    for name in ("val_probs.npy", "dev_probs.npy", "dev.csv", "config.json"):
        assert (out / name).exists()
    for name in ("val_probs.npy", "dev_probs.npy"):
        p = np.load(out / name)
        assert p.shape == (32, 4)
        assert np.allclose(p.sum(1), 1, atol=1e-5)
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["consistency_loss"] == lam and cfg["seed"] == 42
    assert (out / "model").exists()


def test_optuna_runs_and_records_trials(tiny_model, tmp_path):
    out = tmp_path / "opt"
    main(["--model", tiny_model, "--optuna", "2", "--smoke", "24", "--out", str(out), "--no_log"])
    cfg = json.loads((out / "config.json").read_text())
    assert len(cfg["optuna"]["trials"]) == 2
    assert {"lr", "epochs", "batch_size"} <= set(cfg["optuna"]["best_params"])


def test_predict_reloads_checkpoint(tiny_model, tmp_path):
    from dico import predict

    out = tmp_path / "run"
    main(["--model", tiny_model, "--epochs", "1", "--smoke", "16", "--out", str(out),
          "--no_log", "--save_model"])
    first = np.load(out / "dev_probs.npy")
    assert first.shape == (16, 4)
    # full-split prediction from the saved checkpoint, in the contract's row order
    import sys
    sys.argv = ["predict", "--ckpt", str(out / "model"), "--out", str(out)]
    predict.main()
    assert np.load(out / "val_probs.npy").shape == (456, 4)
    assert np.load(out / "dev_probs.npy").shape == (660, 4)
    assert np.allclose(np.load(out / "dev_probs.npy").sum(1), 1, atol=1e-5)


def test_pick_best_ranks_by_val_f1_and_skips_non_baseline(tmp_path):
    from dico.pick_best import collect

    def make(name, **cfg):
        d = tmp_path / name
        d.mkdir()
        (d / "config.json").write_text(json.dumps(cfg))

    make("E1_a_s42", model="a", val_weighted_f1=0.60, best_epoch=3)
    make("E1_b_s42", model="b", val_weighted_f1=0.72, best_epoch=4)
    make("E1_c_s42", model="c", val_weighted_f1=0.99, smoke=8)                    # smoke run: skipped
    make("E1_d_s42_cl0.5", model="d", val_weighted_f1=0.90, consistency_loss=0.5)  # not a baseline: skipped
    make("E1_e_s43", model="e", val_weighted_f1=0.95)                              # other seed: skipped
    rows = collect("E1", 42, runs_dir=tmp_path)
    assert [r["model"] for r in rows] == ["b", "a"]
