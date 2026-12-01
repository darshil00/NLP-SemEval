import csv

from dico.data import load_split, track1_path
from dico.evaluate import score


def test_gold_predictions_score_perfectly(tmp_path):
    dev = load_split("dev")
    pred = tmp_path / "gold.csv"
    with pred.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["instance_id", "label"])
        w.writerows(zip(dev["instance_id"], dev["label"]))
    s = score(pred, "dev")
    assert s["weighted_f1"] == s["soft_cons"] == s["hard_cons"] == 1.0
    assert track1_path("dev", "reference").exists()
