"""Test unitari per EnsembleModel e integrazione con calibrazione ed evaluator."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from src.config import FEATURE_NAMES, OFFICIAL_TRAIN_SCALER_STATS
from src.evaluation.evaluator import evaluate_model
from src.modeling.calibration import CalibratedModel, fit_interval_scale, scale_intervals
from src.modeling.ensemble import EnsembleModel, combine_raw_predictions, validate_weights
from src.modeling.models import gru_compact, tcn_delay
from src.preprocessing.contracts import model_inputs
from src.preprocessing.scaler import ArcsinhScaler
from src.protocol.final_protocol import expected_endpoints


class _FixedQuantileModel(nn.Module):
    def __init__(self, values: torch.Tensor, *, normalized: bool, name: str = "dummy"):
        super().__init__()
        self.name = name
        self.output_is_normalized = normalized
        self.register_buffer("values", values.clone())

    def forward(self, batch):
        b = batch["last_clear_target_raw"].shape[0]
        return self.values.unsqueeze(0).expand(b, -1, -1, -1).contiguous()


def _synthetic_batch(scaler: ArcsinhScaler, batch_size: int = 4) -> dict:
    gen = torch.Generator().manual_seed(123)
    th, tf = 12, 15
    last_raw = torch.full((batch_size, 3), 0.40, dtype=torch.float32)
    last_norm = scaler.transform_target(last_raw, target_axis=-1)
    target_raw = torch.full((batch_size, 3, 3), 0.45, dtype=torch.float32)
    return {
        "history_seq": torch.randn((batch_size, th, 31), generator=gen),
        "future_seq": torch.randn((batch_size, tf, 28), generator=gen),
        "history_observed_mask": torch.ones((batch_size, th, 21), dtype=torch.bool),
        "future_observed_mask": torch.ones((batch_size, tf, 18), dtype=torch.bool),
        "history_valid_mask": torch.ones((batch_size, th), dtype=torch.bool),
        "future_valid_mask": torch.ones((batch_size, tf), dtype=torch.bool),
        "history_lengths": torch.full((batch_size,), th, dtype=torch.long),
        "future_lengths": torch.full((batch_size,), tf, dtype=torch.long),
        "hist_clear_steps": torch.randn((batch_size, 3, 30), generator=gen),
        "future_step_features": torch.randn((batch_size, 3, 35), generator=gen),
        "history_clear_positions": torch.tensor([[0, 5, 11]] * batch_size, dtype=torch.long),
        "future_target_positions": torch.tensor([[4, 9, 14]] * batch_size, dtype=torch.long),
        "last_clear_target_raw": last_raw,
        "last_clear_target_norm": last_norm,
        "climate_idx": torch.ones((batch_size,), dtype=torch.long),
        "target_raw": target_raw,
        "target_norm": scaler.transform_target(target_raw, target_axis=-1),
        "target_valid": torch.ones((batch_size, 3, 3), dtype=torch.float32),
        "has_target": torch.ones((batch_size,), dtype=torch.bool),
        "is_spatial_val": torch.zeros((batch_size,), dtype=torch.bool),
        "sample_ids": [f"synthetic:{i}" for i in range(batch_size)],
    }


def test_validate_weights_and_errors():
    assert validate_weights(2) == (0.5, 0.5)
    assert np.allclose(validate_weights(2, [0.25, 0.75]), (0.25, 0.75))
    with pytest.raises(ValueError):
        validate_weights(1)
    with pytest.raises(ValueError):
        validate_weights(2, [-0.1, 1.1])
    with pytest.raises(ValueError):
        validate_weights(2, [0.3, 0.3])


def test_ensemble_averages_in_raw_space_and_preserves_ordering():
    scaler = ArcsinhScaler(stats_dict=OFFICIAL_TRAIN_SCALER_STATS)
    raw_a = torch.tensor([[[0.10, 0.30, 0.50]] * 3] * 3, dtype=torch.float32)
    raw_b = torch.tensor([[[0.20, 0.50, 0.90]] * 3] * 3, dtype=torch.float32)
    norm_a = scaler.transform_target(raw_a, target_axis=-2)

    m_a = _FixedQuantileModel(norm_a, normalized=True, name="m_a")
    m_b = _FixedQuantileModel(raw_b, normalized=False, name="m_b")
    ens = EnsembleModel([m_a, m_b], scaler=scaler, weights=[0.25, 0.75]).eval()
    assert ens.output_is_normalized is False

    batch = _synthetic_batch(scaler, batch_size=2)
    out = ens(model_inputs(batch))
    expected = combine_raw_predictions([raw_a.expand(2, -1, -1, -1), raw_b.expand(2, -1, -1, -1)], [0.25, 0.75])
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-6)
    assert (torch.diff(out, dim=-1) >= 0).all()


def test_ensemble_real_models_calibration_and_evaluator():
    scaler = ArcsinhScaler(stats_dict=OFFICIAL_TRAIN_SCALER_STATS)
    batch = _synthetic_batch(scaler, batch_size=4)
    before_hist = batch["hist_clear_steps"].clone()
    before_fut = batch["future_seq"].clone()

    torch.manual_seed(42)
    m_gru = gru_compact.build_model(list(FEATURE_NAMES), scaler, {"hidden": 16, "ablation": "no_calendar"}).eval()
    m_tcn = tcn_delay.build_model(
        list(FEATURE_NAMES), scaler, {"hidden": 16, "n_blocks": 1, "ff_dim": 32, "ablation": "none"}
    ).eval()
    ens = EnsembleModel([m_gru, m_tcn], scaler=scaler).eval()

    with torch.no_grad():
        raw_pred = ens(model_inputs(batch))
    # Le ablation diverse tra i membri non devono mutare il batch condiviso.
    assert torch.equal(batch["hist_clear_steps"], before_hist)
    assert torch.equal(batch["future_seq"], before_fut)

    factors, counts = fit_interval_scale(
        {"y_pred": raw_pred.numpy(), "y_true": batch["target_raw"].numpy(), "target_valid": batch["target_valid"].numpy()}
    )
    assert counts == [12, 12, 12]
    calibrated = CalibratedModel(ens, scaler, factors).eval()
    with torch.no_grad():
        cal_pred = calibrated(model_inputs(batch))
    assert torch.equal(raw_pred[..., 1], cal_pred[..., 1])
    torch.testing.assert_close(cal_pred, scale_intervals(raw_pred, factors))

    report = evaluate_model(
        calibrated, [batch], scaler=scaler, device="cpu",
        model_name="ensemble_calibrated", split_name="custom", return_predictions=True,
    )
    assert report["metadata"]["forecast_kind"] == "probabilistic"
    assert report["metadata"]["output_is_normalized"] is False
    assert np.isfinite(report["overall"]["wis"])


def test_expected_endpoints_includes_ensemble():
    endpoints = expected_endpoints(["cnn_grud", "tcn_delay"])
    assert len(endpoints) == 12
    assert endpoints[-2:] == ["ensemble", "ensemble_calibrated"]