from __future__ import annotations

import numpy as np

METRIC_SCHEMA = "greenearthnet.metrics.e32.v1"
LEGACY_METRIC_SCHEMA = "greenearthnet.metrics.legacy.v1"
WINDOW_COUNTS_SCHEMA = "greenearthnet.window_counts.v1"
WINDOW_COUNT_FIELDS = ("n_windows_population", "n_windows_evaluated")
POINT_ONLY_NAMES = frozenset(("persistence", "ridge_history_point", "ridge_weather_future_point"))
CONVENTIONS = {
    "support": "target_valid & finite(target_raw) & abs(target_raw)<=1",
    "mase": "teacher_mae_all_over_naive_mae_available",
    "relmae_persistence": "matched_support_mae_ratio",
    "crps": "twice_trapezoidal_pinball_integral_no_extrapolation",
    "wis": "three_quantile_wis_candidate_raw_support_pending_group_ratification",
    "point_only": "q1_metrics_no_probabilistic_scores",
}


def count_windows(mask: np.ndarray) -> int:
    """Conta le finestre con almeno un elemento selezionato."""
    return int(mask.any(axis=tuple(range(1, mask.ndim))).sum())


def effective_mask(y, valid):
    """Controlla e restituisce la maschera dei target validi."""
    y, valid = np.asarray(y), np.asarray(valid)
    if y.shape != valid.shape or not ((valid == 0) | (valid == 1)).all():
        raise ValueError("Maschera di evaluation non conforme.")
    if not np.isfinite(y[valid.astype(bool)]).all():
        raise ValueError("Target dichiarato valido non finito.")
    return valid.astype(bool) & np.isfinite(y) & (np.abs(y) <= 1.0)


def metric_inputs(pred, kind, quantiles=(0.1, 0.5, 0.9)):
    """Prepara le predizioni per il calcolo delle metriche."""
    p = np.asarray(pred)
    q = tuple(float(v) for v in quantiles)
    if p.ndim != 4 or p.shape[-1] != len(q) or not np.isfinite(p).all():
        raise ValueError("Predizioni non conformi.")
    if kind == "point_only":
        if q == (0.5,):
            return p, q
        if q != (0.1, 0.5, 0.9) or not (
            np.array_equal(p[..., 0], p[..., 1])
            and np.array_equal(p[..., 1], p[..., 2])
        ):
            raise ValueError("Forecast point-only non degenere.")
        return p[..., 1:2], (0.5,)
    if kind != "probabilistic" or q != (0.1, 0.5, 0.9):
        raise ValueError("Tipo di forecast o griglia non conforme.")
    if (np.diff(p, axis=-1) < 0).any():
        raise ValueError("Quantili non ordinati.")
    return p, q


def metric_metadata(kind, prediction_quantiles=(0.1, 0.5, 0.9)):
    """Metadati dello schema delle metriche."""
    if kind not in ("point_only", "probabilistic"):
        raise ValueError("Tipo di forecast non valido.")
    return {
        "metric_schema": METRIC_SCHEMA,
        "forecast_kind": kind,
        "prediction_quantiles": list(prediction_quantiles),
        "metric_conventions": dict(CONVENTIONS),
    }


def report_schema(report):
    """Restituisce lo schema di un report."""
    meta, overall = report.get("metadata", {}), report.get("overall", {})
    if report.get("window_counts_schema") not in (None, WINDOW_COUNTS_SCHEMA):
        raise ValueError("Schema dei conteggi delle finestre sconosciuto.")
    schema = meta.get("metric_schema")
    if schema == METRIC_SCHEMA:
        if "crps_quantile_approx" in overall or meta.get("metric_conventions") != CONVENTIONS:
            raise ValueError("Report E.3.2 con alias storico o convenzioni incoerenti.")
        return schema
    if schema is not None:
        raise ValueError(f"Schema metriche sconosciuto: {schema}")
    if "crps_quantile_approx" in overall and "wis" not in overall:
        return LEGACY_METRIC_SCHEMA
    if "crps_quantile_approx" in overall:
        raise ValueError("Report non versionato con metriche ambigue.")
    return None


def require_current_report(report):
    """Errore se il report non usa lo schema corrente."""
    if report_schema(report) != METRIC_SCHEMA:
        raise ValueError("Report non E.3.2: usare verifica legacy o rigenerare da predizioni originali.")
