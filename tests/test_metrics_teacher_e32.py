"""Conformita' E.3.2: solo fixture sintetiche, nessun dataset o modello."""
from __future__ import annotations

import hashlib
import importlib.util
import os
import warnings
from pathlib import Path

import numpy as np
import pytest

from src.evaluation.official import OFFICIAL_METRICS_PATH, OFFICIAL_SHA256
from src.evaluation.report_metrics import compute_all_metrics, compute_metrics_slice

Q = (0.1, 0.5, 0.9)
VIS = ("NDVI", "GNDVI", "EVI")


def load_teacher_oracle(path):
    """Verifica i byte originali anche quando il file dei docenti è esterno al checkout."""
    path = Path(path).resolve()
    if hashlib.sha256(path.read_bytes()).hexdigest() != OFFICIAL_SHA256:
        pytest.fail(f"SHA-256 dello script dei docenti non conforme: {path}")
    spec = importlib.util.spec_from_file_location("teacher_metrics_e32", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session")
def teacher():
    return load_teacher_oracle(os.environ.get("TEACHER_METRICS_PATH", OFFICIAL_METRICS_PATH))


def test_external_teacher_oracle_requires_original_bytes(tmp_path):
    copy = tmp_path / "teacher_metrics.py"
    original = OFFICIAL_METRICS_PATH.read_bytes()
    copy.write_bytes(original)
    assert callable(load_teacher_oracle(copy).metrics)
    copy.write_bytes(original + b"\n")
    with pytest.raises(pytest.fail.Exception, match="SHA-256"):
        load_teacher_oracle(copy)


def assert_teacher_equal(got, expected):
    """Verifica tutte le chiavi dell'oracolo, non soltanto un sottoinsieme."""
    assert set(expected) <= set(got)
    for key, value in expected.items():
        if key in ("n_items", "n_windows"):
            assert got[key] == value, key
        else:
            np.testing.assert_allclose(got[key], value, atol=1e-12, rtol=1e-12,
                                       equal_nan=True, err_msg=key)


@pytest.mark.parametrize("seed", [42, 43, 44])
@pytest.mark.parametrize("point", [False, True])
def test_by_vi_and_breakdowns(teacher, seed, point):
    rng = np.random.default_rng(seed)
    y = rng.uniform(-0.9, 0.9, (8, 3, 3))
    y[0, :, :] = np.array([[-1.0, 1.0, 0.0], [1.01, -1.01, 0.4], [0.2, 0.3, -0.5]])
    valid = rng.random(y.shape) > 0.2
    valid[0, :, :] = True
    valid[1, 0, :] = False
    y[1, 0, :] = [np.nan, np.inf, -np.inf]
    valid[2, 1, 1] = False  # placeholder finito escluso
    naive = rng.uniform(-0.8, 0.8, (8, 3))
    naive[1:3, 0] = np.nan
    naive[4, 1] = np.inf
    med = rng.uniform(-1.3, 1.3, y.shape)  # nessun clipping delle predizioni
    pred = med[..., None] if point else np.stack((med - 0.2, med, med + 0.3), axis=-1)
    quantiles = (0.5,) if point else Q
    climate = np.array([1, 2, 1, 2, 1, 2, 1, 2])
    spatial = np.arange(8) < 4
    report = compute_all_metrics(y, pred, valid, naive, climate, spatial, quantiles)
    expected_y = np.where(valid, y, np.nan)
    # Tutti i VI, l'intero split sintetico e i due sottoinsiemi interni sintetici.
    for j, vi in enumerate(VIS):
        exp = teacher.metrics(pred[:, :, j, :], expected_y[:, :, j], naive[:, j], quantiles)
        assert_teacher_equal(report["by_target"][vi], exp)
        for h in range(3):
            exp = teacher.metrics(pred[:, h:h+1, j, :], expected_y[:, h:h+1, j], naive[:, j], quantiles)
            assert_teacher_equal(report["by_step_and_target"][f"step_{h+1}"][vi], exp)
        for selection in (spatial, ~spatial):
            sub = compute_all_metrics(y[selection], pred[selection], valid[selection], naive[selection],
                                      quantiles=quantiles)
            exp = teacher.metrics(pred[selection, :, j, :], expected_y[selection, :, j],
                                  naive[selection, j], quantiles)
            assert_teacher_equal(sub["by_target"][vi], exp)
    for label, selection in (("spatial", spatial), ("temporal", ~spatial)):
        sub = compute_all_metrics(y[selection], pred[selection], valid[selection], naive[selection],
                                  quantiles=quantiles)
        for key in sub["overall"]:
            np.testing.assert_allclose(report["by_val_type"][label][key], sub["overall"][key], equal_nan=True)
    for label, cls in (("BSk", 1), ("Cfa", 2)):
        sel = climate == cls
        sub = compute_all_metrics(y[sel], pred[sel], valid[sel], naive[sel], quantiles=quantiles)
        for key in sub["overall"]:
            np.testing.assert_allclose(report["by_climate"][label][key], sub["overall"][key], equal_nan=True)
    assert report["overall"]["n_items"] == report["macro_overall"]["n_items"]
    assert report["macro_overall"]["n_windows"] == 8
    assert report["overall"]["n_valid"] == np.sum(valid & np.isfinite(y) & (np.abs(y) <= 1))
    if point:
        for field in ("wis", "crps", "pinball_loss", "coverage", "mpiw", "picp"):
            assert field not in report["overall"]
    else:
        assert "crps_quantile_approx" not in report["overall"]
        assert report["overall"]["wis"] == pytest.approx(2 * report["overall"]["pinball_loss"])
        assert report["macro_overall"]["wis"] == pytest.approx(np.mean([report["by_target"][v]["wis"] for v in VIS]))


def test_mase_vs_relmae(teacher):
    y = np.full((2, 3), 0.5)
    med = np.array([[0.6, 0.6, 0.6], [0.9, 0.9, 0.9]])
    p = np.stack((med - 0.1, med, med + 0.1), axis=-1)
    naive = np.array([0.3, np.nan])
    got = compute_metrics_slice(y, p, np.ones_like(y, bool), np.broadcast_to(naive[:, None], y.shape))
    assert_teacher_equal(got, teacher.metrics(p, y, naive, Q))
    assert got["mase"] == pytest.approx(1.25)
    assert got["relmae_persistence"] == pytest.approx(0.5)
    assert got["n_items"] == 6 and got["n_mase_valid"] == 3


def test_threshold_and_wis_crps_manual():
    y = np.array([[-1., 1., 1.01], [-1.01, 0.5, 0.0]])
    # Il target 0 e' mascherato, anche se finito; gli outlier non entrano in nessuna metrica.
    valid = np.array([[True, True, True], [True, True, False]])
    med = y + np.array([[0.2, -0.4, 99], [99, 0.3, 99]])
    p = np.stack((med - 0.1, med, med + 0.5), axis=-1)
    got = compute_metrics_slice(y, p, valid)
    include = np.array([[True, True, False], [False, True, False]])
    d = y[include, None] - p[include]
    rho = np.maximum(np.array(Q) * d, (np.array(Q) - 1) * d)
    assert got["n_items"] == got["n_valid"] == 3
    assert got["crps"] == pytest.approx((rho @ np.array([0.4, 0.8, 0.4])).mean())
    assert got["wis"] == pytest.approx(2.0 * rho.mean())
    assert got["crps"] != pytest.approx(got["wis"])
    assert got["mae"] == pytest.approx(0.3)


@pytest.mark.parametrize("case", ["empty", "single", "zero_naive", "missing_naive", "tiny", "perfect", "zero_target"])
@pytest.mark.parametrize("point", [False, True])
def test_edge_cases(teacher, case, point):
    y = np.array([[0.4, 0.5, 0.6], [0.2, 0.3, 0.4]])
    naive = np.array([0.1, 0.1])
    med = y + 0.2
    if case == "empty":
        y = np.full_like(y, 1.5)
    elif case == "single":
        y.flat[1:] = np.nan
    elif case == "zero_naive":
        y[:] = 0.1
    elif case == "missing_naive":
        naive[:] = np.nan
    elif case == "tiny":
        y[:] = 1e-15
        naive[:] = 0
        med[:] = 2e-15
    elif case == "perfect":
        med = y.copy()
    elif case == "zero_target":
        y[:] = 0
    p = med[..., None] if point else np.stack((med - 0.2, med, med + 0.2), axis=-1)
    qs = (0.5,) if point else Q
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # media del riferimento su array vuoto
        expected = teacher.metrics(p, y, naive, qs)
    got = compute_metrics_slice(y, p, np.isfinite(y), np.broadcast_to(naive[:, None], y.shape), qs)
    assert_teacher_equal(got, expected)
    assert got["n_windows"] == 2
    if case == "tiny":
        assert got["wmape"] == pytest.approx(1.)
        assert got["mase"] == pytest.approx(1.)
        assert np.isnan(got["relmae_persistence"])  # tolleranza diagnostica storica
    if case == "zero_naive":
        assert np.isnan(got["naive_mae"]) and np.isnan(got["mase"])
    if case == "single":
        assert np.isnan(got["mae_std"])


def test_crossing_and_noncanonical_quantiles(teacher):
    y = np.array([[0.5, 0.5, 0.5]])
    p = np.array([[[0.8, 0.6, 0.3], [0.2, 0.6, 0.8], [0.3, 0.5, 0.7]]])
    naive = np.array([0.2])
    got = compute_metrics_slice(y, p, np.ones_like(y, bool), np.broadcast_to(naive[:, None], y.shape))
    assert_teacher_equal(got, teacher.metrics(p, y, naive, Q))
    assert got["crossing_rate"] == got["quantile_crossing_rate"] == pytest.approx(1/3)
    assert np.isnan(got["mpiw"])  # diagnostica storica, differente da interval_width docente
    q = (0.2, 0.5, 0.8)
    got = compute_metrics_slice(y, p, np.ones_like(y, bool), np.broadcast_to(naive[:, None], y.shape), q)
    assert_teacher_equal(got, teacher.metrics(p, y, naive, q))
    assert np.isnan(got["wis"])  # il piano definisce WIS soltanto per Q canonici


@pytest.mark.parametrize("kind", ["no_mask", "non_binary", "bad_shape", "target_nan", "pred_nan_masked", "pred_inf_outside", "bad_naive_shape", "bad_quantiles"])
def test_data_contract(kind):
    y = np.zeros((2, 3, 3))
    p = np.zeros((2, 3, 3, 3))
    valid = np.ones_like(y)
    naive = np.zeros((2, 3))
    qs = Q
    if kind == "no_mask":
        valid = None
    elif kind == "non_binary":
        valid.flat[0] = 0.5
    elif kind == "bad_shape":
        p = p[:, :, :, :2]
    elif kind == "target_nan":
        y.flat[0] = np.nan
    elif kind == "pred_nan_masked":
        valid.flat[0] = 0
        p.flat[0] = np.nan
    elif kind == "pred_inf_outside":
        y.flat[0] = 1.1
        p.flat[0] = np.inf
    elif kind == "bad_naive_shape":
        naive = np.zeros(2)
    elif kind == "bad_quantiles":
        qs = (0.1, 0.49, 0.9)
    with pytest.raises(ValueError):
        compute_all_metrics(y, p, valid, naive, quantiles=qs)


def test_valid_prediction_nan_is_rejected_slice():
    with pytest.raises(ValueError, match="Predizioni non finite"):
        compute_metrics_slice(np.array([[0.2]]), np.array([[[0.1, np.nan, 0.3]]]), np.array([[True]]))


def test_missing_naive_argument_and_point_only():
    y = np.array([[0.1, 0.4, 0.7]])
    p = (y + 0.1)[..., None]
    got = compute_metrics_slice(y, p, np.ones_like(y, bool), quantiles=(0.5,))
    assert got["mae"] == pytest.approx(0.1)
    assert got["n_mase_valid"] == 0
    assert np.isnan(got["mase"]) and np.isnan(got["relmae_persistence"])
    assert "wis" not in got and "crps" not in got


def test_last_observation_oracle(teacher):
    """La persistenza fornita al nucleo resta raw, causale e specifica per VI."""
    names = [f"target_history_{n}" for n in teacher.TARGET_NAMES]
    h = np.array([[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]],
                  [[0.2, 0.3, 0.4], [0.3, 0.4, np.nan], [0.4, 0.5, np.inf]]])
    missing = np.zeros_like(h, bool)
    missing[0, 2, 0] = True
    missing[1, :, 1] = True
    naive = teacher.last_observation(h, missing, names)
    np.testing.assert_allclose(naive, [[0.4, 0.8, 0.9], [0.4, np.nan, 0.4]], equal_nan=True)
    y = np.full((2, 3, 3), 0.5)
    p = (y + 0.1)[..., None]
    got = compute_all_metrics(y, p, np.ones_like(y, bool), naive, quantiles=(0.5,))
    for i, vi in enumerate(VIS):
        assert_teacher_equal(got["by_target"][vi], teacher.metrics(p[:, :, i], y[:, :, i], naive[:, i], (0.5,)))


@pytest.mark.parametrize("n", [0, 2])
def test_all_masked_or_zero_windows(teacher, n):
    y = np.full((n, 3, 3), 0.4)
    p = np.zeros((n, 3, 3, 3))
    naive = np.zeros((n, 3))
    report = compute_all_metrics(y, p, np.zeros_like(y, bool), naive)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for i, vi in enumerate(VIS):
            exp = teacher.metrics(p[:, :, i], np.full((n, 3), np.nan), naive[:, i], Q)
            assert_teacher_equal(report["by_target"][vi], exp)
    assert report["overall"]["n_windows"] == report["macro_overall"]["n_windows"] == n
    assert report["overall"]["n_items"] == report["macro_overall"]["n_items"] == 0
