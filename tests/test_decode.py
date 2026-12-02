import numpy as np
import pytest

from dico import decode
from dico.data import LABEL2ID, REV_PERM, load_split, pair_index
from dico.decode import NEG, joint_decode, pair_stats


def random_probs(n, seed):
    return np.random.default_rng(seed).dirichlet(np.ones(4) * 0.7, size=n)


@pytest.fixture(scope="module")
def dev():
    return load_split("dev")


def test_rev_perm_round_trips():
    assert (REV_PERM[REV_PERM] == np.arange(4)).all()
    assert REV_PERM[LABEL2ID["FORWARD_ENTAILMENT"]] == LABEL2ID["BACKWARD_ENTAILMENT"]


def test_consistent_argmax_pairs_are_unchanged():
    probs = np.array([[0.1, 0.7, 0.1, 0.1],   # a: FWD
                      [0.1, 0.1, 0.6, 0.2],   # b: BWD  -> already consistent
                      [0.5, 0.2, 0.2, 0.1]])  # unpaired
    out = joint_decode(probs, [(0, 1)])
    assert out.tolist() == probs.argmax(1).tolist()


def test_inconsistent_pair_is_resolved_jointly():
    probs = np.array([[0.05, 0.60, 0.30, 0.05],   # a prefers FWD
                      [0.05, 0.55, 0.35, 0.05]])  # b also prefers FWD -> inconsistent
    out = joint_decode(probs, [(0, 1)])
    # FWD/BWD scores .60*.35=.21 ; BWD/FWD scores .30*.55=.165 -> FWD/BWD
    assert out.tolist() == [LABEL2ID["FORWARD_ENTAILMENT"], LABEL2ID["BACKWARD_ENTAILMENT"]]


@pytest.mark.parametrize("seed", range(5))
def test_non_neg_pairs_are_consistent_and_unpaired_rows_keep_argmax(dev, seed):
    pairs = pair_index(dev)
    probs = random_probs(len(dev), seed)
    out = joint_decode(probs, pairs)
    idx = np.asarray(pairs)
    a, b = idx[:, 0], idx[:, 1]
    non_neg = out[a] != NEG
    assert (out[b][non_neg] == REV_PERM[out[a][non_neg]]).all()
    assert ((out[a] == NEG) == (out[b] == NEG)).all()
    unpaired = np.setdiff1d(np.arange(len(dev)), idx.ravel())
    assert (out[unpaired] == probs[unpaired].argmax(1)).all()


@pytest.mark.parametrize("seed", range(5))
def test_hardcons_never_drops(dev, seed):
    pairs = np.asarray(pair_index(dev))
    gold = dev.label_id.to_numpy()
    probs = random_probs(len(dev), seed)
    probs[np.arange(len(dev)), gold] += 0.3   # make it a weakly informative "model"
    probs /= probs.sum(1, keepdims=True)
    hard = lambda p: ((p[pairs[:, 0]] == gold[pairs[:, 0]]) & (p[pairs[:, 1]] == gold[pairs[:, 1]]))
    before, after = hard(probs.argmax(1)), hard(joint_decode(probs, pairs.tolist()))
    assert not (before & ~after).any()       # every argmax-correct pair stays correct
    assert after.sum() >= before.sum()


def test_pair_stats_counts():
    before = np.array([1, 1, 3, 3])          # pair0 FWD/FWD (inconsistent), pair1 NEG/NEG
    after = np.array([1, 2, 3, 3])
    s = pair_stats(before, after, [(0, 1), (2, 3)])
    assert s == {"pairs": 2, "pairs_changed": 1, "inconsistent_before": 2, "inconsistent_after": 1,
                 "neg_neg_after": 1}


def test_bad_shape_rejected():
    with pytest.raises(ValueError):
        joint_decode(np.ones((3, 3)) / 3, [])


def test_decode_run_never_reads_dev_labels(tmp_path, monkeypatch):
    import inspect

    from dico import data

    dev = load_split("dev")
    np.save(tmp_path / "dev_probs.npy", random_probs(len(dev), 0))
    real_load = data.load_split
    callers = []

    def guarded(split, kind="participant_labeled"):
        callers.append((split, inspect.stack()[1].function))
        return real_load(split, kind)

    monkeypatch.setattr(data, "load_split", guarded)
    res = decode.decode_run(tmp_path, log=False)
    assert callers == [("dev", "load_dev_unlabeled")]   # labels are dropped right after loading
    assert (tmp_path / "dev_joint.csv").exists()
    assert res["pairs"] == len(pair_index(dev))
