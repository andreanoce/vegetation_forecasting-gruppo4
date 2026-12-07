"""Regression tests for R.4 integrated validation."""
import json
import subprocess
import sys
from importlib import import_module

import numpy as np
import pytest

from src.evaluation import plots
from src.evaluation.report_metrics import compute_all_metrics
from src.evaluation.report_schema import metric_metadata


def test_legacy_pipeline_cli(tmp_path):
    destination = tmp_path / "dry-run"

    args = [
        "--mode", "pipeline",
        "--device", "cpu",
        "--run-dir", str(destination),
        "--dry-run",
    ]

    def invoke(module):
        result = subprocess.run(
            [sys.executable, "-m", module, *args],
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(result.stdout)

    legacy = invoke("Modelli.pipeline")
    canonical = invoke("src.cli.pipeline")

    assert legacy
    assert legacy == canonical
    assert not destination.exists()
    assert import_module("Modelli.pipeline") is import_module(
        "src.cli.pipeline"
    )


@pytest.mark.parametrize(
    "function,key",
    [
        ("plot_climate_breakdown", "climate_rmse"),
        ("plot_reliability_diagram", "reliability"),
    ],
)
def test_missing_plot_warns(tmp_path, monkeypatch, function, key):
    y = np.full((2, 3, 3), 0.4)
    pred = np.stack([y - 0.1, y + 0.01, y + 0.1], axis=-1)

    report = compute_all_metrics(
        y,
        pred,
        target_valid=np.ones_like(y, dtype=bool),
        last_clear_raw=np.full((2, 3), 0.3),
        climate_idx=np.array([1, 2]),
    )

    report["metadata"] = dict(
        model_name="r4_fixture",
        split="synthetic",
        **metric_metadata("probabilistic"),
    )

    def fail(*args, **kwargs):
        raise ValueError("R4_MISSING_PLOT")

    monkeypatch.setattr(plots, function, fail)

    with pytest.warns(RuntimeWarning, match="R4_MISSING_PLOT"):
        saved = plots.generate_all_report_plots(
            report,
            tmp_path,
            horizon_metrics=(),
            dpi=60,
        )

    assert key not in saved
    assert not list(tmp_path.glob(f"*_{key}.png"))
    assert saved["calibration"].is_file()

    other = "reliability" if key == "climate_rmse" else "climate_rmse"
    assert saved[other].is_file()
