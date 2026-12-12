"""Regressioni sintetiche per conteggi, quantili e riepiloghi R.3."""
from copy import deepcopy
import json

import numpy as np
import pandas as pd
import pytest
import torch
from torch.nn.functional import softplus

from src.scripts.interactive import riepilogo
from src.evaluation.advanced_metrics import summarize
from src.evaluation.artifact_validation import check_prediction
from src.evaluation.exploratory import run_recipe
from src.evaluation.report_metrics import compute_all_metrics
from src.evaluation.report_schema import WINDOW_COUNTS_SCHEMA, metric_metadata
from src.modeling.quantiles import ordered_quantiles


def test_ordered_quantiles_match_previous_values_and_gradients():
    generator = torch.Generator().manual_seed(7)
    anchor = torch.randn((2, 3), generator=generator, requires_grad=True)
    delta, lower, upper = [torch.randn((2, 3, 3), generator=generator, requires_grad=True)
                           for _ in range(3)]
    inputs = (anchor, delta, lower, upper)
    median = anchor[:, None, :] + delta
    reference = torch.stack((median - softplus(lower), median, median + softplus(upper)), dim=-1)
    actual = ordered_quantiles(*inputs)
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    weight = torch.randn(reference.shape, generator=generator)
    gradients = torch.autograd.grad(actual, inputs, grad_outputs=weight)
    expected = torch.autograd.grad(reference, inputs, grad_outputs=weight)
    for value, previous in zip(gradients, expected):
        torch.testing.assert_close(value, previous, rtol=0, atol=0)


def test_window_counts_distinguish_population_union_and_raw_support(tmp_path):
    import hashlib

    y = np.full((3, 3, 3), 0.4)
    valid = np.zeros_like(y, dtype=bool)
    valid[0, 0, :2] = True
    valid[1, 1, 2] = True
    y[1, 1, 2] = 1.1
    valid[2, 2, 2] = True
    last = np.zeros((3, 3))
    pred = np.repeat((y * 0 + 0.35)[..., None], 3, axis=-1)
    report = compute_all_metrics(y, pred[..., :1], target_valid=valid, last_clear_raw=last, quantiles=(0.5,))
    report["metadata"] = dict(model_name="persistence", **metric_metadata("point_only"))
    assert report["window_counts_schema"] == WINDOW_COUNTS_SCHEMA
    assert {key: report["overall"][key] for key in ("n_windows", "n_windows_population",
                                                    "n_windows_evaluated", "n_valid")} == {
        "n_windows": 3, "n_windows_population": 3, "n_windows_evaluated": 2, "n_valid": 3,
    }
    assert report["macro_overall"]["n_windows_evaluated"] == 2
    assert sum(row["n_windows_evaluated"] for row in report["by_target"].values()) == 3
    assert report["by_step"]["step_2"]["n_windows_evaluated"] == 0

    ids = np.array(["a:0", "b:0", "b:1"])
    provenance = dict(n_windows=len(ids), ids_sha256=hashlib.sha256(b"a:0\nb:0\nb:1\n").hexdigest())
    path = tmp_path / "predictions.npz"
    np.savez(path, sample_ids=ids, y_pred=pred, y_true=y, target_valid=valid, last_clear_raw=last)
    check_prediction(path, provenance, report)
    tampered = deepcopy(report)
    tampered["macro_overall"]["n_windows_evaluated"] = 3
    with pytest.raises(ValueError, match="n_windows_evaluated"):
        check_prediction(path, provenance, tampered)
    del report["window_counts_schema"]
    for row in [report["overall"], report["macro_overall"], *report["by_target"].values(),
                *report["by_step"].values(),
                *(r for step in report["by_step_and_target"].values() for r in step.values())]:
        del row["n_windows_population"], row["n_windows_evaluated"]
    check_prediction(path, provenance, report)

    days = [[1, 3, 5], [6, 8, 10], [2, 6, 8]]
    args = (y, pred, valid, last, ["A", "B", "B"], ["Cfb"] * 3, days, "point_only")
    rows, area_stats = summarize(*args, include_window_counts=True)
    legacy_rows, legacy_area = summarize(*args)
    assert rows[0]["n_windows"] == legacy_rows[0]["n_windows"] == 2
    assert rows[0]["n_windows_population"] == 3
    assert legacy_area[1]["n_windows"] == 1
    assert (area_stats[1]["n_windows_population"], area_stats[1]["n_windows_evaluated"]) == (2, 1)
    lead = next(row for row in rows if row["level"] == "by_lead" and row["group"] == "06-10")
    assert (lead["n_windows_population"], lead["n_windows_evaluated"], lead["n_valid"]) == (2, 1, 1)


def test_interactive_summary_keeps_runs_and_recipes_separate(tmp_path, capsys):
    common = dict(fit={"ids_sha256": "fit"}, selection={"train_val": {"ids_sha256": "selection"}},
                  scaler_sha256="scaler", checkpoint_sha256="checkpoint")
    runs = [run_recipe("tft", {"lr": 0.01, "seed": 42}, **common),
            run_recipe("tft_2", {"lr": 0.002, "seed": 43}, **common),
            run_recipe("tft_3", {"lr": 0.01, "seed": 42, "run_dir": "elsewhere"}, **common)]

    def report(run_id, score):
        metadata = dict(model_name="tft", split="train_val", run_id=run_id, **metric_metadata("probabilistic"))
        row = dict(n_valid=2, n_windows_population=3, n_windows_evaluated=1, wis=score)
        return dict(metadata=metadata, overall=row, macro_overall=row, window_counts_schema=WINDOW_COUNTS_SCHEMA)

    riepilogo(tmp_path, [report("tft", 0.4), report("tft_2", 0.1), report("tft_3", 0.5)], runs,
              {"run_scope": "exploratory"})
    rank = capsys.readouterr().out.split("Classifica per run", 1)[1]
    assert rank.index("0.1000") < rank.index("0.4000") < rank.index("0.5000")
    assert runs[0]["recipe_sha256"] == runs[2]["recipe_sha256"] != runs[1]["recipe_sha256"]
    table = pd.read_csv(tmp_path / "confronto_modelli.csv")
    assert table.run_id.tolist() == ["tft", "tft_2", "tft_3"]
    assert table.recipe_sha256.tolist() == [run["recipe_sha256"] for run in runs]
    assert table.n_windows_evaluated.tolist() == [1, 1, 1]
    assert json.loads((tmp_path / "sessione.json").read_text())["run"] == runs
