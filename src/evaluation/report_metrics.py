from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from src.evaluation.report_schema import WINDOW_COUNT_FIELDS, WINDOW_COUNTS_SCHEMA, count_windows

# Fallback autonomo per lavorare sul branch 'evaluation' prima del merge con 'preprocessing'
try:
    from src.config import CLIMATE_CLASSES, QUANTILES, TARGET_NAMES
except ImportError:
    QUANTILES = (0.1, 0.5, 0.9)
    TARGET_NAMES = [
        "avg_NDVI_clear_sky",
        "avg_GNDVI_clear_sky",
        "avg_EVI_clear_sky",
    ]
    CLIMATE_CLASSES = [
        "unknown",
        "BSk",
        "Cfa",
        "Cfb",
        "Csa",
        "Csb",
        "Dfa",
        "Dfb",
        "Dfc",
    ]

METRIC_EPS = 1e-12
TARGET_THRESHOLD = 1.0
WIS_QUANTILES = (0.1, 0.5, 0.9)


def _short_target_name(raw_name: str) -> str:
    """Trasforma 'avg_NDVI_clear_sky' in 'NDVI' per output leggibili in tabelle e grafici."""
    return raw_name.replace("avg_", "").replace("_clear_sky", "")


def _to_numpy(arr: Any, dtype: Any | None = None) -> np.ndarray:
    """Converte in sicurezza NumPy array, liste o PyTorch Tensor in np.ndarray."""
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    return np.asarray(arr, dtype=dtype) if dtype is not None else np.asarray(arr)


def _validate_quantiles(quantiles: Sequence[float]) -> tuple[np.ndarray, int]:
    """Valida l'ordine strettamente crescente dei quantili e individua l'indice della mediana (0.5)."""
    q_arr = np.asarray(quantiles, dtype=np.float64)
    if q_arr.ndim != 1 or q_arr.size < 1:
        raise ValueError(f"Serve almeno un quantile in 1D, ricevuti: {quantiles}.")
    if not np.isfinite(q_arr).all() or np.any((q_arr <= 0.0) | (q_arr >= 1.0)):
        raise ValueError(f"Tutti i quantili devono essere in (0, 1), ricevuti: {quantiles}.")
    if np.any(np.diff(q_arr) <= 0.0):
        raise ValueError(f"I quantili devono essere strettamente crescenti, ricevuti: {quantiles}.")

    if q_arr.size == 1:
        return q_arr, 0  # previsione puntuale
    median_matches = np.flatnonzero(q_arr == 0.5)
    if median_matches.size == 0:
        raise ValueError(f"La lista dei quantili deve includere la mediana 0.5, ricevuti: {quantiles}.")
    return q_arr, int(median_matches[0])

def _empty_metrics_dict(q_arr: np.ndarray, n_windows: int = 0) -> dict[str, float | int]:
    """Schema per slice vuote; le metriche probabilistiche non valgono per Q=1."""
    result: dict[str, float | int] = dict.fromkeys(
        ("mse", "mse_std", "rmse", "rmse_std", "mae", "mae_std",
         "wmape", "wmape_std", "naive_mae", "mase", "mase_std",
         "relmae_persistence"), float("nan"),
    )
    result.update(n_items=0, n_windows=n_windows, n_valid=0, n_mase_valid=0,
                  n_windows_population=n_windows, n_windows_evaluated=0)
    if q_arr.size > 1:
        result.update(dict.fromkeys(
            ("pinball_loss", "pinball_loss_std", "crps", "crps_std", "wis",
             "coverage", "interval_width", "crossing_rate", "picp", "mpiw",
             "calibration_error", "quantile_calibration_error", "quantile_crossing_rate"),
            float("nan"),
        ))
        for q in q_arr:
            result[f"pinball_q{q:.2f}"] = float("nan")
            result[f"pinball_q{q:.2f}_std"] = float("nan")
            result[f"pinball_q{int(round(q * 100)):02d}"] = float("nan")
            result[f"empirical_coverage_q{int(round(q * 100)):02d}"] = float("nan")
    return result


def _compute_macro_average(
    by_target: dict[str, dict[str, float | int]],
    q_arr: np.ndarray,
    overall: dict[str, float | int],
) -> dict[str, float | int]:
    """
    Calcola la media aritmetica equa (peso 1/C per ciascun indice) delle metriche in `by_target`.
    I conteggi degli item vengono sommati; le finestre condivise non vengono duplicate.
    Le deviazioni standard macro sono medie diagnostiche, non deviazioni pooled.
    """
    template = _empty_metrics_dict(q_arr)
    if not by_target:
        return {**template, **{key: overall[key] for key in WINDOW_COUNT_FIELDS}}

    count_keys = {"n_items", "n_valid", "n_mase_valid"}
    result: dict[str, float | int] = {}
    for key in template:
        if key in count_keys:
            result[key] = int(sum(int(m.get(key, 0)) for m in by_target.values()))
        elif key in ("n_windows", *WINDOW_COUNT_FIELDS):
            result[key] = int(overall[key])
        else:
            vals = [
                float(m[key])
                for m in by_target.values()
                if m.get(key) is not None and np.isfinite(m[key])
            ]
            result[key] = float(np.mean(vals)) if vals else float("nan")
    return result

def compute_metrics_slice(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    valid_mask: np.ndarray,
    last_clear_bcast: np.ndarray | None = None,
    quantiles: Sequence[float] = QUANTILES,
    eps: float = METRIC_EPS,
) -> dict[str, float | int]:
    """Metriche raw su una slice (N, ...) con finestre sul primo asse.

    Le metriche ufficiali (MSE, RMSE, MAE, WMAPE, MASE, pinball, CRPS, coverage,
    interval width, crossing, pinball per quantile e relative std) sono calcolate
    DIRETTAMENTE da `metrics.metrics()` dei docenti (src.evaluation.official), senza
    reimplementazione. La slice viene appiattita in item (finestra, step[, VI]):
    tutte le metriche ufficiali sono medie sugli item validi, quindi il pooling
    e' identico a quello dello script. Qui si aggiungono solo diagnostiche interne
    che lo script non fornisce (RelMAE, WIS, PICP/MPIW, calibrazione per quantile).

    La maschera interna vale True per un target valido (opposta a target_mask).
    Q=1 identifica una previsione puntuale.
    """
    from src.evaluation import official

    q_arr, med_idx = _validate_quantiles(quantiles)
    y_true = _to_numpy(y_true, dtype=np.float64)
    y_pred = _to_numpy(y_pred, dtype=np.float64)
    mask = _to_numpy(valid_mask)
    if y_true.ndim == 0 or y_pred.shape != (*y_true.shape, q_arr.size):
        raise ValueError("Shape della slice delle metriche non conforme.")
    if mask.shape != y_true.shape or not np.all((mask == 0) | (mask == 1)):
        raise ValueError("Shape o valori di valid_mask non conformi.")
    if last_clear_bcast is not None:
        last_clear_bcast = _to_numpy(last_clear_bcast, dtype=np.float64)
        if last_clear_bcast.shape != y_true.shape:
            raise ValueError("Shape di last_clear_bcast non conforme.")
    valid_mask = mask.astype(bool) & np.isfinite(y_true) & (np.abs(y_true) <= TARGET_THRESHOLD)
    n_valid = int(valid_mask.sum())
    result = _empty_metrics_dict(q_arr, n_windows=int(y_true.shape[0]))
    result.update(n_items=n_valid, n_valid=n_valid, n_windows_evaluated=count_windows(valid_mask))
    if n_valid == 0:
        return result

    yt = y_true[valid_mask]
    yp = y_pred[valid_mask]
    if not np.isfinite(yp).all():
        raise ValueError("Predizioni non finite sugli item validi.")

    # --- Metriche ufficiali: chiamata diretta a metrics.metrics() dei docenti. ---
    # Ogni item (finestra, step[, VI]) diventa una riga con un solo step; il target
    # mascherato diventa NaN come richiesto dallo script, la soglia |y|<=1 la applica lo script.
    n_q = q_arr.size
    target_items = np.where(mask.astype(bool), y_true, np.nan).reshape(-1, 1)
    pred_items = y_pred.reshape(-1, 1, n_q)
    naive_items = (np.full(target_items.shape[0], np.nan) if last_clear_bcast is None
                   else last_clear_bcast.reshape(-1))
    official_out = official.metrics(pred_items, target_items, naive_items, [float(q) for q in q_arr],
                                    threshold=TARGET_THRESHOLD)
    if official_out["n_items"] != n_valid:
        raise RuntimeError("Popolazione degli item diversa da quella dello script ufficiale.")
    result.update(official_out)
    result["n_windows"] = int(y_true.shape[0])  # finestre della slice, non item appiattiti

    # --- Diagnostiche interne (non presenti nello script ufficiale). ---
    abs_err = np.abs(yp[:, med_idx] - yt)
    if last_clear_bcast is not None:
        lc = last_clear_bcast[valid_mask]
        has_naive = np.isfinite(lc)
        result["n_mase_valid"] = int(has_naive.sum())
        naive_abs_sum = float(np.abs(yt[has_naive] - lc[has_naive]).sum())
        # RelMAE: rapporto sul supporto comune (il MASE ufficiale viene dallo script).
        if naive_abs_sum > eps:
            result["relmae_persistence"] = float(abs_err[has_naive].sum()) / naive_abs_sum

    if n_q == 1:
        return result

    coverage, interval_width = result["coverage"], result["interval_width"]
    emp_cov_per_q = (yt[:, None] <= yp).mean(axis=0)
    result.update(
        picp=coverage,
        mpiw=interval_width if np.all(yp[:, -1] >= yp[:, 0]) else float("nan"),
        quantile_crossing_rate=result["crossing_rate"],
        calibration_error=float(abs(coverage - (q_arr[-1] - q_arr[0]))),
        quantile_calibration_error=float(np.mean(np.abs(emp_cov_per_q - q_arr))),
    )
    # WIS del piano (mediana + intervallo 80%) = 2 * pinball medio ufficiale.
    if np.array_equal(q_arr, WIS_QUANTILES):
        result["wis"] = float(2.0 * result["pinball_loss"])
    for idx_q, q in enumerate(q_arr):
        result[f"pinball_q{int(round(q * 100)):02d}"] = result[f"pinball_q{q:.2f}"]
        result[f"empirical_coverage_q{int(round(q * 100)):02d}"] = float(emp_cov_per_q[idx_q])
    return result


def compute_all_metrics(
    y_true: Any,
    y_pred: Any,
    target_valid: Any | None = None,
    last_clear_raw: Any | None = None,
    climate_idx: Any | None = None,
    is_spatial_val: Any | None = None,
    quantiles: Sequence[float] = QUANTILES,
    target_names: Sequence[str] = TARGET_NAMES,
    climate_classes: Sequence[str] = CLIMATE_CLASSES,
) -> dict[str, Any]:
    """
    Calcola il report completo delle metriche in scala originale, con breakdown per:
      - overall: aggregato su tutti i campioni, step e indici
      - by_target: NDVI, GNDVI, EVI
      - by_step: step_1, step_2, step_3
      - by_step_and_target: incrocio (step, indice) per curve di degrado
      - by_climate: per classe climatica di Köppen (se climate_idx è fornito)
      - by_val_type: spatial vs temporal (se is_spatial_val contiene entrambe le tipologie)

    Shape attese:
      - y_true:          (N, H, C)       es. (N, 3, 3)
      - y_pred:          (N, H, C, Q)    es. (N, 3, 3, 3) con Q quantili ordinati; Q=1 puntuale
      - target_valid:    (N, H, C)       obbligatoria (1.0/True = valido, 0.0/False = mascherato)
      - last_clear_raw:  (N, C)          opzionale (può contenere NaN se indice mai osservato)
      - climate_idx:     (N,)            opzionale (indici interi in climate_classes)
      - is_spatial_val:  (N,)            opzionale (booleani per split spatial/temporal)
    """
    yt = _to_numpy(y_true, dtype=np.float64)
    yp = _to_numpy(y_pred, dtype=np.float64)
    q_arr, _ = _validate_quantiles(quantiles)

    if yt.ndim != 3:
        raise ValueError(f"y_true deve avere shape (N, H, C), trovata {yt.shape}.")
    n_samples, n_steps, n_targets = yt.shape
    expected_yp_shape = (n_samples, n_steps, n_targets, len(q_arr))
    if yp.shape != expected_yp_shape:
        raise ValueError(
            f"y_pred deve avere shape {expected_yp_shape}, trovata {yp.shape}."
        )
    if len(target_names) != n_targets:
        raise ValueError(
            f"target_names ha lunghezza {len(target_names)}, ma C={n_targets}."
        )

    if not np.isfinite(yp).all():
        raise ValueError("Predizioni non finite.")
    if target_valid is None:
        raise ValueError("target_valid obbligatoria per il Data Contract.")
    # Validazione strutturale prima della soglia raw, applicata in compute_metrics_slice.
    if target_valid is not None:
        tv = _to_numpy(target_valid)
        if tv.shape != yt.shape:
            raise ValueError(f"target_valid deve avere shape {yt.shape}, trovata {tv.shape}.")
        if not np.all((tv == 0) | (tv == 1)):
            raise ValueError("target_valid non binaria.")
        if not np.isfinite(yt[tv.astype(bool)]).all():
            raise ValueError("Target valido non finito.")
        valid_mask = tv.astype(bool) & np.isfinite(yt)
    else:
        valid_mask = np.isfinite(yt)

    # Broadcast di last_clear_raw da (N, C) a (N, H, C) per il MASE
    last_clear_bcast: np.ndarray | None = None
    if last_clear_raw is not None:
        lc = _to_numpy(last_clear_raw, dtype=np.float64)
        if lc.shape == (n_samples, n_targets):
            last_clear_bcast = np.broadcast_to(lc[:, None, :], yt.shape)
        elif lc.shape == yt.shape:
            last_clear_bcast = lc
        else:
            raise ValueError(
                f"last_clear_raw deve avere shape {(n_samples, n_targets)} o {yt.shape}, trovata {lc.shape}."
            )

    short_names = [_short_target_name(name) for name in target_names]

    # 1. Globale
    overall = compute_metrics_slice(
        y_true=yt,
        y_pred=yp,
        valid_mask=valid_mask,
        last_clear_bcast=last_clear_bcast,
        quantiles=q_arr,
    )

    # 2. Per indice di vegetazione (NDVI, GNDVI, EVI)
    by_target: dict[str, dict[str, float | int]] = {}
    for c_idx, name in enumerate(short_names):
        lc_slice = None if last_clear_bcast is None else last_clear_bcast[:, :, c_idx]
        by_target[name] = compute_metrics_slice(
            y_true=yt[:, :, c_idx],
            y_pred=yp[:, :, c_idx, :],
            valid_mask=valid_mask[:, :, c_idx],
            last_clear_bcast=lc_slice,
            quantiles=q_arr,
        )

    macro_overall = _compute_macro_average(by_target, q_arr, overall)

    # 3. Per orizzonte (step_1, step_2, step_3)
    by_step: dict[str, dict[str, float | int]] = {}
    by_step_and_target: dict[str, dict[str, dict[str, float | int]]] = {}
    for h_idx in range(n_steps):
        step_key = f"step_{h_idx + 1}"
        lc_step = None if last_clear_bcast is None else last_clear_bcast[:, h_idx, :]
        by_step[step_key] = compute_metrics_slice(
            y_true=yt[:, h_idx, :],
            y_pred=yp[:, h_idx, :, :],
            valid_mask=valid_mask[:, h_idx, :],
            last_clear_bcast=lc_step,
            quantiles=q_arr,
        )

        by_step_and_target[step_key] = {}
        for c_idx, name in enumerate(short_names):
            lc_sc = None if last_clear_bcast is None else last_clear_bcast[:, h_idx, c_idx]
            by_step_and_target[step_key][name] = compute_metrics_slice(
                y_true=yt[:, h_idx, c_idx],
                y_pred=yp[:, h_idx, c_idx, :],
                valid_mask=valid_mask[:, h_idx, c_idx],
                last_clear_bcast=lc_sc,
                quantiles=q_arr,
            )

    report: dict[str, Any] = {
        "window_counts_schema": WINDOW_COUNTS_SCHEMA,
        "n_samples": int(n_samples),
        "quantiles": [float(q) for q in q_arr],
        "overall": overall,
        "macro_overall": macro_overall,
        "by_target": by_target,
        "by_step": by_step,
        "by_step_and_target": by_step_and_target,
    }

    # 4. Per classe climatica di Köppen (opzionale)
    if climate_idx is not None:
        c_arr = _to_numpy(climate_idx, dtype=np.int64)
        if c_arr.shape != (n_samples,):
            raise ValueError(f"climate_idx deve avere shape {(n_samples,)}, trovata {c_arr.shape}.")

        by_climate: dict[str, dict[str, float | int]] = {}
        for cls_id in sorted(int(v) for v in np.unique(c_arr)):
            cls_name = (
                climate_classes[cls_id]
                if 0 <= cls_id < len(climate_classes)
                else f"class_{cls_id}"
            )
            sel = c_arr == cls_id
            lc_sel = None if last_clear_bcast is None else last_clear_bcast[sel]
            slice_metrics = compute_metrics_slice(
                y_true=yt[sel],
                y_pred=yp[sel],
                valid_mask=valid_mask[sel],
                last_clear_bcast=lc_sel,
                quantiles=q_arr,
            )
            slice_metrics["n_samples"] = int(np.sum(sel))
            by_climate[cls_name] = slice_metrics
        report["by_climate"] = by_climate

    # 5. Breakdown spatial vs temporal (solo se entrambi sono presenti, es. train_val)
    if is_spatial_val is not None:
        sp_arr = _to_numpy(is_spatial_val, dtype=bool)
        if sp_arr.shape != (n_samples,):
            raise ValueError(
                f"is_spatial_val deve avere shape {(n_samples,)}, trovata {sp_arr.shape}."
            )
        has_spatial = bool(np.any(sp_arr))
        has_temporal = bool(np.any(~sp_arr))
        if has_spatial and has_temporal:
            by_val_type: dict[str, dict[str, float | int]] = {}
            for label, mask_sel in (("spatial", sp_arr), ("temporal", ~sp_arr)):
                lc_sel = None if last_clear_bcast is None else last_clear_bcast[mask_sel]
                slice_metrics = compute_metrics_slice(
                    y_true=yt[mask_sel],
                    y_pred=yp[mask_sel],
                    valid_mask=valid_mask[mask_sel],
                    last_clear_bcast=lc_sel,
                    quantiles=q_arr,
                )
                slice_metrics["n_samples"] = int(np.sum(mask_sel))
                by_val_type[label] = slice_metrics
            report["by_val_type"] = by_val_type

    return report
