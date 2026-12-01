import numpy as np

from dico.data import LABELS, REV, REV_PERM, grouped_split, load_split, pair_index


def test_rev_is_involution():
    for label in LABELS:
        assert REV[REV[label]] == label
    assert (REV_PERM[REV_PERM] == np.arange(len(LABELS))).all()


def test_grouped_split_has_no_pair_leakage():
    train = load_split("train")
    tr, val = grouped_split(train, val_frac=0.15, seed=42)
    assert len(tr) + len(val) == len(train)
    assert not set(tr["pair_id"]) & set(val["pair_id"])
    assert 0.10 < val["pair_id"].nunique() / train["pair_id"].nunique() < 0.20
    assert set(val["label"]) == set(LABELS)


def test_train_dev_disjoint():
    assert not set(load_split("train")["pair_id"]) & set(load_split("dev")["pair_id"])


def test_pair_index_links_reverse_labels():
    dev = load_split("dev")
    pairs = pair_index(dev)
    assert pairs
    for a, b in pairs:
        assert dev.at[a, "pair_id"] == dev.at[b, "pair_id"]
        assert REV[dev.at[a, "label"]] == dev.at[b, "label"]
