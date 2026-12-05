"""Paper tables from the JSONL logs (dico/analysis/make_tables.py)."""

import json

import numpy as np

from dico.analysis.make_tables import best_prompt, load_logs, main_table, summarize, system_id


def _line(run, decoding, f1, seed=42, model="m", val=None, time="2026-12-04T00:00:00", who="x"):
    cfg = {"val_weighted_f1": val} if val is not None else {}
    return json.dumps({"time": time, "who": who, "exp": run.split("_")[0], "model": model, "seed": seed,
                       "split": "dev", "decoding": decoding, "weighted_f1": f1, "soft_cons": f1, "hard_cons": f1,
                       "pred_path": f"/somewhere/results/runs/{run}/dev.csv", "config": cfg})


def test_system_id_strips_seed_only():
    assert system_id("E6_deberta-v3-large_s43") == "E6_deberta-v3-large"
    assert system_id("E7_deberta-v3-large_s42_f0.25") == "E7_deberta-v3-large_f0.25"
    assert system_id("E3_deberta-v3-large_s44_cl0.5") == "E3_deberta-v3-large_cl0.5"
    assert system_id("E0_majority") == "E0_majority"
    assert system_id("E4_qwen2.5-7b-instruct-prompt-names_defs-k8_s43") == "E4_qwen2.5-7b-instruct-prompt-names_defs-k8"


def test_duplicates_and_mixed_model_names_group_by_folder(tmp_path):
    lines = [_line("E4_q-lora_s42", "argmax", 0.80, model="q-lora", time="2026-12-03T00:00:00"),
             _line("E4_q-lora_s42", "argmax", 0.80, model="q-lora", time="2026-12-04T00:00:00"),  # duplicate
             _line("E4_q-lora_s43", "argmax", 0.90, seed=43, model="q-lora"),
             _line("E4_q-lora_s42", "joint", 0.85, model="Qwen/Qwen2.5-7B", who="aditya"),
             _line("E4_q-lora_s43", "joint", 0.95, seed=43, model="Qwen/Qwen2.5-7B", who="aditya")]
    (tmp_path / "x.jsonl").write_text("\n".join(lines) + "\n")
    agg = summarize(load_logs(tmp_path)).set_index(["system", "decoding"])
    assert set(agg.index) == {("E4_q-lora", "argmax"), ("E4_q-lora", "joint")}
    assert agg.loc[("E4_q-lora", "argmax"), "n"] == 2
    assert np.isclose(agg.loc[("E4_q-lora", "argmax"), "weighted_f1_mean"], 0.85)
    assert np.isclose(agg.loc[("E4_q-lora", "joint"), "weighted_f1_mean"], 0.90)


def test_best_prompt_uses_validation_not_dev(tmp_path):
    lines = [_line("E4_qwen2.5-7b-instruct-prompt-names_defs-k8_s42", "argmax", 0.90, val=0.20),
             _line("E4_qwen2.5-7b-instruct-prompt-letters_defs-k4_s42", "argmax", 0.30, val=0.40),
             _line("E4_qwen2.5-1.5b-instruct-prompt-names_defs-k0_s42", "argmax", 0.10, val=0.90)]
    (tmp_path / "x.jsonl").write_text("\n".join(lines) + "\n")
    agg = summarize(load_logs(tmp_path))
    assert best_prompt(agg, "7b") == "E4_qwen2.5-7b-instruct-prompt-letters_defs-k4"
    tex = main_table(agg)
    assert "letters, defs" in tex and "names, defs" not in tex
