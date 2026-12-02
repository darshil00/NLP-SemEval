import numpy as np
import pytest

from dico import data, ensemble
from dico.data import load_split, val_part


def test_simplex_grid_sums_to_one():
    for k in (1, 2, 3):
        grid = ensemble.simplex_grid(k, 0.1)
        assert all(abs(w.sum() - 1) < 1e-9 and (w >= 0).all() for w in grid)
    assert len(ensemble.simplex_grid(2, 0.1)) == 11


def test_choose_weights_prefers_the_better_member():
    val = val_part()
    gold = val.label_id.to_numpy()
    good = np.full((len(val), 4), 0.1)
    good[np.arange(len(val)), gold] = 0.7
    noise = np.random.default_rng(0).dirichlet(np.ones(4), size=len(val))
    w, score = ensemble.choose_weights([noise, good], gold, data.pair_index(val))
    assert w[1] > w[0] and score == pytest.approx(1.0)


def test_run_uses_only_val_labels(tmp_path, monkeypatch):
    nv, nd = len(val_part()), len(load_split("dev"))
    rng = np.random.default_rng(1)
    runs = []
    for i in range(2):
        d = tmp_path / f"m{i}"
        d.mkdir()
        np.save(d / "val_probs.npy", rng.dirichlet(np.ones(4), size=nv))
        np.save(d / "dev_probs.npy", rng.dirichlet(np.ones(4), size=nd))
        runs.append(str(d))
    real_load = data.load_split

    def guarded(split, kind="participant_labeled"):
        df = real_load(split, kind)
        if split == "dev":  # dev may be loaded only to strip its labels (load_dev_unlabeled)
            import inspect
            assert inspect.stack()[1].function == "load_dev_unlabeled", "dev labels read outside load_dev_unlabeled"
        return df

    monkeypatch.setattr(data, "load_split", guarded)
    monkeypatch.setattr(ensemble, "RUNS_DIR", tmp_path)
    res = ensemble.run(runs, name="t", log=False)
    out = res["dir"]
    assert abs(sum(res["config"]["weights"]) - 1) < 1e-9
    for name, n in (("val_probs.npy", nv), ("dev_probs.npy", nd)):
        p = np.load(out / name)
        assert p.shape == (n, 4)
        np.testing.assert_allclose(p.sum(1), 1.0)
    assert (out / "dev.csv").exists() and (out / "dev_joint.csv").exists()


def test_missing_val_probs_is_an_error(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    np.save(d / "dev_probs.npy", np.full((660, 4), 0.25))
    with pytest.raises(FileNotFoundError):
        ensemble.run([str(d)], name="x", log=False)
