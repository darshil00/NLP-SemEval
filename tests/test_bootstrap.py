"""Paired bootstrap (dico/analysis/bootstrap.py)."""

import numpy as np
import pytest

from dico.analysis.bootstrap import metrics, paired_bootstrap, read_preds, units
from dico.data import RUNS_DIR, load_split, pair_index
from dico.evaluate import score

LR_RUN = RUNS_DIR / "E0_lexical_lr_s42"


def _toy(seed=0, n_pairs=40, n_single=15):
    rng = np.random.default_rng(seed)
    n = 2 * n_pairs + n_single
    pairs = [(2 * i, 2 * i + 1) for i in range(n_pairs)]
    gold = rng.integers(0, 4, size=n)
    return gold, pairs


def test_units_keep_pairs_together():
    us = units(7, [(0, 3), (5, 1)])
    assert [list(u) for u in us[:2]] == [[0, 3], [5, 1]]
    assert sorted(int(u[0]) for u in us[2:]) == [2, 4, 6]
    assert sum(len(u) for u in us) == 7


def test_identical_systems_give_zero_interval():
    gold, pairs = _toy()
    pred = np.random.default_rng(1).integers(0, 4, size=len(gold))
    res = paired_bootstrap(pred, pred, gold, pairs, n=200).set_index("metric")
    assert (res[["diff", "ci_low", "ci_high"]].to_numpy() == 0).all()


def test_better_system_has_positive_interval():
    gold, pairs = _toy(n_pairs=150, n_single=40)
    rng = np.random.default_rng(2)
    noisy = np.where(rng.random(len(gold)) < 0.5, rng.integers(0, 4, size=len(gold)), gold)
    res = paired_bootstrap(noisy, gold, gold, pairs, n=300).set_index("metric")
    assert res.loc["weighted_f1", "ci_low"] > 0
    assert res.loc["hard_cons", "ci_low"] > 0


@pytest.mark.skipif(not (LR_RUN / "dev.csv").exists(), reason="run `python -m dico.baselines --no_log` first")
@pytest.mark.parametrize("name", ["dev.csv", "dev_joint.csv"])
def test_full_sample_matches_official_scorer(name):
    path = LR_RUN / name
    if not path.exists():
        pytest.skip(f"{path} missing")
    dev = load_split("dev")
    ours = metrics(read_preds(path, dev), dev["label_id"].to_numpy(), np.asarray(pair_index(dev)))
    official = score(path)
    assert ours["weighted_f1"] == pytest.approx(official["classification"]["weighted_f1"], abs=1e-9)
    assert ours["soft_cons"] == pytest.approx(official["consistency"]["soft_cons"], abs=1e-9)
    assert ours["hard_cons"] == pytest.approx(official["consistency"]["hard_cons"], abs=1e-9)
