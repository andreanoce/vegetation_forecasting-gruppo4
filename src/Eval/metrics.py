from __future__ import annotations

from typing import Any, Sequence

import numpy as np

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
    if q_arr.ndim != 1 or q_arr.size < 2:
        raise ValueError(f"Servono almeno 2 quantili in 1D, ricevuti: {quantiles}.")
    if not np.isfinite(q_arr).all() or np.any((q_arr <= 0.0) | (q_arr >= 1.0)):
        raise ValueError(f"Tutti i quantili devono essere in (0, 1), ricevuti: {quantiles}.")
    if np.any(np.diff(q_arr) <= 0.0):
        raise ValueError(f"I quantili devono essere strettamente crescenti, ricevuti: {quantiles}.")

    median_matches = np.flatnonzero(np.isclose(q_arr, 0.5, atol=1e-6))
    if median_matches.size == 0:
        raise ValueError(f"La lista dei quantili deve includere la mediana 0.5, ricevuti: {quantiles}.")
    return q_arr, int(median_matches[0])

def _empty_metrics_dict(q_arr: np.ndarray) -> dict[str, float | int]:
    """Restituisce un dizionario metriche vuoto (tutti NaN, conteggi a 0) per slice senza dati validi."""
    result: dict[str, float | int] = {
        "rmse": float("nan"),
        "mae": float("nan"),
        "wmape": float("nan"),
        "mase": float("nan"),  # alias legacy, non MASE classico
        "relmae_persistence": float("nan"),
        "pinball_loss": float("nan"),
    }
    for q in q_arr:
        result[f"pinball_q{int(round(q * 100)):02d}"] = float("nan")
    result.update(
        {
            "crps": float("nan"),  # alias legacy
            "crps_quantile_approx": float("nan"),
            "picp": float("nan"),
            "calibration_error": float("nan"),
            "quantile_calibration_error": float("nan"),
            "mpiw": float("nan"),
            "quantile_crossing_rate": float("nan"),
        }
    )
    for q in q_arr:
        result[f"empirical_coverage_q{int(round(q * 100)):02d}"] = float("nan")
    result.update(
        {
            "n_valid": 0,
            "n_mase_valid": 0,
        }
    )
    return result

def _compute_macro_average(
    by_target: dict[str, dict[str, float | int]],
    q_arr: np.ndarray,
) -> dict[str, float | int]:
    """
    Calcola la media aritmetica equa (peso 1/C per ciascun indice) delle metriche in `by_target`.
    I conteggi (`n_valid`, `n_mase_valid`) vengono sommati per mantenere lo stesso schema di `overall`.
    """
    template = _empty_metrics_dict(q_arr)
    if not by_target:
        return template

    count_keys = {"n_valid", "n_mase_valid"}
    result: dict[str, float | int] = {}
    for key in template:
        if key in count_keys:
            result[key] = int(sum(int(m.get(key, 0)) for m in by_target.values()))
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
    """
    Calcola tutte le metriche puntuali, probabilistiche e diagnostiche su una generica slice
    di shape (...,) per y_true/valid_mask e (..., Q) per y_pred, tutte in scala originale.
    """
    q_arr, med_idx = _validate_quantiles(quantiles)
    n_valid = int(np.sum(valid_mask))
    if n_valid == 0:
        return _empty_metrics_dict(q_arr)

    # Accumulo in float64 per evitare drift numerico su decine di migliaia di finestre
    yt = y_true[valid_mask].astype(np.float64)      # (M,)
    yp = y_pred[valid_mask].astype(np.float64)      # (M, Q)

    # --- 1. Metriche puntuali sulla mediana (q = 0.5) ---
    y_med = yp[:, med_idx]
    err = yt - y_med
    abs_err = np.abs(err)

    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err * err)))

    denom_wmape = float(np.sum(np.abs(yt)))
    wmape = float(np.sum(abs_err) / denom_wmape) if denom_wmape > eps else float("nan")

    # MASE horizon-matched (RelMAE rispetto alla persistenza sullo stesso orizzonte h:
    # |y_{t+h} - y_hat| / |y_{t+h} - y_t|). Fissa Persistence = 1.0 su ogni split/orizzonte
    # ed esclude le finestre in cui last_clear_target_raw è NaN.
    if last_clear_bcast is not None:
        lc = last_clear_bcast[valid_mask].astype(np.float64)
        mase_ok = np.isfinite(lc)
        n_mase_valid = int(np.sum(mase_ok))
        if n_mase_valid > 0:
            model_abs_sum = float(np.sum(abs_err[mase_ok]))
            naive_abs_sum = float(np.sum(np.abs(yt[mase_ok] - lc[mase_ok])))
            mase = float(model_abs_sum / naive_abs_sum) if naive_abs_sum > eps else float("nan")
        else:
            mase = float("nan")
    else:
        n_mase_valid = 0
        mase = float("nan")

    # --- 2. Metriche probabilistiche sui quantili ---
    # L_q(y, y_hat) = max(q * (y - y_hat), (q - 1) * (y - y_hat))
    diff = yt[:, None] - yp                                                     # (M, Q)
    pinball_matrix = np.maximum(q_arr[None, :] * diff, (q_arr[None, :] - 1.0) * diff)
    pinball_per_q = np.mean(pinball_matrix, axis=0)                             # (Q,)
    pinball_loss = float(np.mean(pinball_per_q))

    # CRPS approssimato dai quantili: 2 * media(Pinball Loss)
    # Proprietà: su previsioni deterministiche (q10 == q50 == q90) coincide esattamente con la MAE
    crps = float(2.0 * pinball_loss)

    # --- 3. Diagnostiche di calibrazione e sanità probabilistica ---
    y_low = yp[:, 0]
    y_high = yp[:, -1]
    picp = float(np.mean((yt >= y_low) & (yt <= y_high)))
    nominal_coverage = float(q_arr[-1] - q_arr[0])
    calibration_error = float(abs(picp - nominal_coverage))
    emp_cov_per_q = np.mean(yt[:, None] <= yp, axis=0)  # (Q,) -> P(y <= y_hat_q)
    quantile_calibration_error = float(np.mean(np.abs(emp_cov_per_q - q_arr)))
    mpiw = float(np.mean(y_high - y_low)) if np.all(y_high >= y_low) else float("nan")

    # Quantile crossing: almeno una coppia adiacente viola q_k <= q_{k+1}
    crossed = np.any(yp[:, :-1] > yp[:, 1:], axis=1)
    quantile_crossing_rate = float(np.mean(crossed))

    result: dict[str, float | int] = {
        "rmse": rmse,
        "mae": mae,
        "wmape": wmape,
        "mase": mase,  # alias legacy
        "relmae_persistence": mase,
        "pinball_loss": pinball_loss,
    }
    for idx_q, q in enumerate(q_arr):
        result[f"pinball_q{int(round(q * 100)):02d}"] = float(pinball_per_q[idx_q])

    result.update(
        {
            "crps": crps,  # alias legacy
            "crps_quantile_approx": crps,
            "picp": picp,
            "calibration_error": calibration_error,
            "quantile_calibration_error": quantile_calibration_error,
            "mpiw": mpiw,
            "quantile_crossing_rate": quantile_crossing_rate,
        }
    )
    for idx_q, q in enumerate(q_arr):
        result[f"empirical_coverage_q{int(round(q * 100)):02d}"] = float(emp_cov_per_q[idx_q])
    result.update(
        {
            "n_valid": n_valid,
            "n_mase_valid": n_mase_valid,
        }
    )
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
      - y_pred:          (N, H, C, Q)    es. (N, 3, 3, 3) con Q quantili ordinati
      - target_valid:    (N, H, C)       opzionale (1.0/True = valido, 0.0/False = mascherato)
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
    # Maschera di validita': combina target_valid con isfinite(y_true)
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

    macro_overall = _compute_macro_average(by_target, q_arr)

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