from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence, Union

import numpy as np
import pandas as pd
import torch
from torch import nn
from src.preprocessing.contracts import model_inputs, supervised_mask, validate_output, prediction_diagnostics
try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

from src.evaluation.report_metrics import (
    CLIMATE_CLASSES,
    QUANTILES,
    TARGET_NAMES,
    compute_all_metrics,
)

from src.evaluation.report_schema import (METRIC_SCHEMA, LEGACY_METRIC_SCHEMA, WINDOW_COUNT_FIELDS,
    metric_inputs, metric_metadata, report_schema)

DEFAULT_SUMMARY_METRICS = (
    "rmse",
    "mae",
    "wmape",
    "mase",
    "relmae_persistence",
    "pinball_loss",
    "crps",
    "wis",
    "coverage",
    "interval_width",
    "picp",
    "mpiw",
    "quantile_crossing_rate",
)
# Il confine del forward e' ora la allowlist di src.preprocessing.contracts.model_inputs.


def _to_numpy(arr: Any, dtype: Any | None = None) -> np.ndarray:
    """Converte in sicurezza PyTorch Tensor, ndarray o liste in np.ndarray."""
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    return np.asarray(arr, dtype=dtype) if dtype is not None else np.asarray(arr)




def _sanitize_for_json(obj: Any) -> Any:
    """
    Rende un oggetto 100% conforme a JSON standard (RFC 8259):
    converte scalari/array NumPy in tipi Python nativi e trasforma NaN/Inf in None (null).
    """
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_for_json(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def _fmt_metric(val: Any, width: int = 8, precision: int = 4) -> str:
    """Formatta un valore numerico per la stampa tabellare gestendo None e NaN."""
    if val is None:
        return f"{'n/a':>{width}}"
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return f"{str(val):>{width}}"
    if not math.isfinite(fval):
        return f"{'n/a':>{width}}"
    return f"{fval:>{width}.{precision}f}"

def _sanitize_prefix(name: str, default: str = "eval") -> str:
    """Rimuove caratteri non validi per i nomi file su Windows/Linux (es. :, /, \\, spazi)."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name).strip())
    cleaned = cleaned.strip("._-")
    return cleaned or default

def evaluate_model(
    model: Callable[[Mapping[str, Any]], torch.Tensor],
    dataloader: Iterable[Mapping[str, Any]],
    scaler: Any | None = None,
    device: Union[str, torch.device] = "cpu",
    model_name: str | None = None,
    split_name: str = "custom",
    output_is_normalized: bool | None = None,
    quantiles: Sequence[float] = QUANTILES,
    target_names: Sequence[str] = TARGET_NAMES,
    climate_classes: Sequence[str] = CLIMATE_CLASSES,
    return_predictions: bool = False,
    show_progress: bool = False,
    max_batches: int | None = None,
    *, inference_only: bool = False, forecast_kind: str | None = None,
) -> dict[str, Any]:
    """Inferenza comune; evaluation supervisionata oppure predict senza etichette.

    Gli ID seguono l'ordine reale dei batch, non l'ordine presunto del Dataset.
    Nessuna metrica supervisionata viene prodotta in modalita' inference_only.
    """
    if tuple(quantiles) not in (tuple(QUANTILES), (0.5,)) or tuple(target_names) != tuple(TARGET_NAMES):
        raise ValueError("L'evaluator comune usa l'ordine di quantili e target della consegna.")
    device = torch.device(device)
    name = model_name or getattr(model, "name", None) or model.__class__.__name__
    declared_kind = getattr(model, "forecast_kind", None)
    if declared_kind is not None and forecast_kind is not None and declared_kind != forecast_kind:
        raise ValueError("Tipo di forecast incoerente con il modello.")
    kind = forecast_kind or declared_kind or ("point_only" if tuple(quantiles) == (0.5,) else "probabilistic")
    if kind not in ("point_only", "probabilistic") or (kind == "probabilistic" and tuple(quantiles) != tuple(QUANTILES)):
        raise ValueError("Tipo di forecast o griglia non valido.")
    normalized = output_is_normalized
    if normalized is None:
        if not hasattr(model, "output_is_normalized"):
            raise ValueError("Dichiarare la scala delle predizioni del modello.")
        normalized = bool(model.output_is_normalized)
    if normalized and scaler is None:
        raise ValueError("Serve lo scaler del checkpoint per l'inversa dei target.")
    is_module = isinstance(model, nn.Module)
    was_training = model.training if is_module else False
    if is_module:
        model.to(device).eval()
    pred_list, true_list, valid_list, last_list, climate_list, spatial_list = [], [], [], [], [], []
    sample_ids = []
    has_ids = None
    t0 = time.perf_counter()
    iterator = tqdm(dataloader, desc=f"Eval [{name} | {split_name}]", leave=False) if show_progress and tqdm is not None else dataloader
    try:
        with torch.inference_mode():
            for i, batch in enumerate(iterator):
                if max_batches is not None and i >= max_batches:
                    break
                # B deriva dagli input, non dalla presenza di target.
                b = batch["history_seq"].shape[0] if "history_seq" in batch else batch["last_clear_target_raw"].shape[0]
                if not inference_only:
                    mask = supervised_mask(batch, key="target_raw")
                    if mask.shape[0] != b:
                        raise ValueError("Batch dei target non allineato agli input.")
                    true_list.append(_to_numpy(batch["target_raw"], dtype=np.float32))
                    valid_list.append(_to_numpy(mask, dtype=bool))
                    last_list.append(_to_numpy(batch["last_clear_target_raw"], dtype=np.float32))
                    climate_list.append(_to_numpy(batch["climate_idx"], dtype=np.int64))
                    spatial_list.append(_to_numpy(batch["is_spatial_val"], dtype=bool))
                pred = model(model_inputs(batch, device))
                if not isinstance(pred, torch.Tensor):
                    pred = torch.as_tensor(pred, dtype=torch.float32, device=device)
                validate_output(pred, b, quantiles=quantiles)
                raw = scaler.inverse_transform_target(pred, target_axis=-2) if normalized else pred
                validate_output(raw, b, quantiles=quantiles)
                raw_np = _to_numpy(raw, dtype=np.float32)
                if not np.isfinite(raw_np).all():
                    raise ValueError("Predizioni non finite dopo conversione a float32.")
                pred_list.append(raw_np)
                ids = batch.get("sample_ids")
                if has_ids is None:
                    has_ids = ids is not None
                if has_ids != (ids is not None):
                    raise ValueError("Presenza degli ID incoerente fra batch.")
                if ids is not None:
                    if len(ids) != b:
                        raise ValueError("Numero di ID non allineato alle predizioni.")
                    sample_ids.extend(str(s) for s in ids)
    finally:
        if is_module:
            model.train(was_training)
    elapsed = time.perf_counter() - t0
    if not pred_list:
        raise ValueError("Il DataLoader non ha prodotto predizioni.")
    yp = np.concatenate(pred_list, axis=0)
    if has_ids and len(set(sample_ids)) != len(sample_ids):
        raise ValueError("ID ripetuti durante l'evaluation.")
    metric_pred, metric_q = metric_inputs(yp, kind, quantiles)
    # Conserva il formato del trasporto, esplicitato nei metadati.
    bundle = {"y_pred": yp}
    if has_ids:
        bundle["sample_ids"] = np.asarray(sample_ids, dtype=str)
    if inference_only:
        report = {"n_samples": len(yp), "quantiles": list(metric_q)}
    else:
        yt, valid = np.concatenate(true_list), np.concatenate(valid_list)
        if not valid.any():
            raise ValueError("Nessun target valido: nessuna evaluation supervisionata possibile.")
        last, climate, spatial = np.concatenate(last_list), np.concatenate(climate_list), np.concatenate(spatial_list)
        report = compute_all_metrics(yt, metric_pred, target_valid=valid, last_clear_raw=last,
                                     climate_idx=climate, is_spatial_val=spatial,
                                     quantiles=metric_q, target_names=target_names,
                                     climate_classes=climate_classes)
        bundle.update(y_true=yt, target_valid=valid, last_clear_target_raw=last,
                      climate_idx=climate, is_spatial_val=spatial)
    report["prediction_diagnostics"] = prediction_diagnostics(metric_pred)
    if kind == "point_only":
        for key in ("quantile_crossing_rate", "mpiw"):
            report["prediction_diagnostics"][key] = None
    report["metadata"] = {"model_name": name, "split": split_name, "device": str(device),
                          "output_is_normalized": bool(normalized), "n_samples": len(yp),
                          "elapsed_sec": round(elapsed, 4), "samples_per_sec": round(len(yp) / max(elapsed, 1e-9), 2),
                          "inference_only": bool(inference_only), "sample_ids_present": bool(has_ids),
                          **metric_metadata(kind, quantiles)}
    if return_predictions or inference_only:
        report["predictions"] = bundle
    return report


def flatten_metrics_report(report: Mapping[str, Any]) -> pd.DataFrame:
    """
    Appiattisce un report gerarchico di `evaluate_model` / `compute_all_metrics`
    in un DataFrame tabellare pronto per l'export CSV.
    """
    meta = report.get("metadata", {})
    model_name = meta.get("model_name", "unknown")
    split_name = meta.get("split", "unknown")
    rows: list[dict[str, Any]] = []

    def _add_row(level: str, group: str, sub_group: str, metrics_dict: Mapping[str, Any]) -> None:
        row: dict[str, Any] = {
            "model": model_name,
            "split": split_name,
            "level": level,
            "group": group,
            "sub_group": sub_group,
            "metric_schema": report_schema(report),
            "forecast_kind": meta.get("forecast_kind"),
        }
        if report.get("window_counts_schema") is not None:
            row["window_counts_schema"] = report["window_counts_schema"]
        row.update(metrics_dict)
        rows.append(row)

    if "overall" in report:
        _add_row("overall", "all", "", report["overall"])

    if "macro_overall" in report:
        _add_row("macro_overall", "all", "", report["macro_overall"])

    for target_key, m in report.get("by_target", {}).items():
        _add_row("by_target", target_key, "", m)

    for step_key, m in report.get("by_step", {}).items():
        _add_row("by_step", step_key, "", m)

    for step_key, target_map in report.get("by_step_and_target", {}).items():
        for target_key, m in target_map.items():
            _add_row("by_step_and_target", step_key, target_key, m)

    for climate_key, m in report.get("by_climate", {}).items():
        _add_row("by_climate", climate_key, "", m)

    for val_key, m in report.get("by_val_type", {}).items():
        _add_row("by_val_type", val_key, "", m)

    if report.get("prediction_diagnostics") is not None:
        _add_row("prediction_diagnostics", "all", "", report["prediction_diagnostics"])
    return pd.DataFrame(rows)


def print_metrics_summary(
    report: Mapping[str, Any],
    show_climate: bool = False,
) -> None:
    """Stampa a terminale un riepilogo ordinato delle metriche principali."""
    if report_schema(report) != METRIC_SCHEMA:
        raise ValueError("Riepilogo non versionato/legacy: non usare le etichette delle metriche E.3.2.")
    meta = report.get("metadata", {})
    model_name = meta.get("model_name", "Model")
    split_name = meta.get("split", "split")
    n_samples = meta.get("n_samples", report.get("n_samples", 0))
    elapsed = meta.get("elapsed_sec")
    time_str = f" | {elapsed:.2f}s" if isinstance(elapsed, (int, float)) else ""

    header = f"Evaluation Summary: {model_name} on '{split_name}' (N={n_samples}{time_str})"
    line = "=" * max(len(header), 92)
    print(f"\n{line}\n{header}\n{line}")

    cols = ("rmse", "mae", "wmape", "mase", "relmae_persistence", "pinball_loss", "crps", "wis", "coverage", "interval_width", "quantile_crossing_rate")
    col_labels = ("RMSE", "MAE", "WMAPE", "MASE", "RelMAE", "Pinball", "CRPS", "WIS*", "Coverage", "Width", "Cross")
    col_header = f"{'Slice':<14}" + "".join(f"{lbl:>9}" for lbl in col_labels)

    def _print_block(title: str, mapping: Mapping[str, Mapping[str, Any]]) -> None:
        if not mapping:
            return
        print(f"\n{title}")
        print(col_header)
        print("-" * len(col_header))
        for label, m in mapping.items():
            vals = "".join(_fmt_metric(m.get(c), width=9, precision=4) for c in cols)
            print(f"{label:<14}{vals}")

    overall_block: dict[str, Mapping[str, Any]] = {}
    if "overall" in report:
        overall_block["overall"] = report["overall"]
    if "macro_overall" in report:
        overall_block["macro_overall"] = report["macro_overall"]

    _print_block("Overall", overall_block)
    _print_block("By Target", report.get("by_target", {}))
    _print_block("By Horizon", report.get("by_step", {}))

    if "by_val_type" in report:
        _print_block("By Validation Type", report["by_val_type"])
    if show_climate and "by_climate" in report:
        _print_block("By Climate (Köppen)", report["by_climate"])

    print("WIS*: candidate raw support; group ratification pending.")
    print(f"{line}\n")


def save_evaluation_results(
    report: Mapping[str, Any],
    output_dir: Union[str, Path],
    prefix: str | None = None,
    save_predictions: bool = False,
) -> dict[str, Path]:

    if report_schema(report) != METRIC_SCHEMA:
        raise ValueError("Export richiede metadati E.3.2; non riscrivere report storici.")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = report.get("metadata", {})
    if prefix is None:
        m_name = str(meta.get("model_name", "model"))
        s_name = str(meta.get("split", "eval"))
        raw_prefix = f"{m_name}_{s_name}"
    else:
        raw_prefix = str(prefix)
    safe_prefix = _sanitize_prefix(raw_prefix, default="eval")

    if save_predictions and ("predictions" not in report or "sample_ids" not in report["predictions"]):
        raise ValueError("Export riproducibile: servono predizioni e ID dei batch.")
    json_payload = {k: v for k, v in report.items() if k != "predictions"}
    json_path = out_dir / f"{safe_prefix}_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(_sanitize_for_json(json_payload), f, indent=2, allow_nan=False)

    df_flat = flatten_metrics_report(json_payload)
    csv_path = out_dir / f"{safe_prefix}_metrics.csv"
    df_flat.to_csv(csv_path, index=False)

    saved_paths: dict[str, Path] = {"json": json_path, "csv": csv_path}

    if save_predictions and "predictions" in report:
        npz_path = out_dir / f"{safe_prefix}_predictions.npz"
        np.savez_compressed(npz_path, **report["predictions"])
        saved_paths["predictions"] = npz_path

    return saved_paths


def load_evaluation_report(path: Union[str, Path]) -> dict[str, Any]:
    """Carica un report JSON salvato da `save_evaluation_results`."""
    in_path = Path(path)
    if not in_path.exists():
        raise FileNotFoundError(f"Report di valutazione non trovato: {in_path}")
    with open(in_path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_comparison_table(
    reports: Sequence[Union[str, Path, Mapping[str, Any]]],
    section: str = "overall",
    group: str | None = None,
    metrics: Sequence[str] = DEFAULT_SUMMARY_METRICS,
    save_csv_path: Union[str, Path, None] = None,
    *,
    include_window_counts: bool = False,
) -> pd.DataFrame:
    """
    Aggrega più report di valutazione (dizionari in memoria o percorsi a file JSON)
    in un'unica tabella comparativa tra modelli e split (es. val_id, ood_s, ood_t).

    Esempi:
      - `section="overall"` -> confronta le metriche globali
      - `section="by_target", group="NDVI"` -> confronta solo NDVI
      - `section="by_step", group="step_3"` -> confronta solo il 3° orizzonte
    """
    rows: list[dict[str, Any]] = []
    schemas = set()

    for item in reports:
        rep = load_evaluation_report(item) if isinstance(item, (str, Path)) else item
        meta = rep.get("metadata", {})
        schema = report_schema(rep)
        if schema == LEGACY_METRIC_SCHEMA or (schema is None and rep.get("overall")):
            raise ValueError("Confronto legacy/non versionato: ricalcolare in una nuova sessione, senza riscrivere gli originali.")
        schemas.add(schema)
        if len(schemas) > 1:
            raise ValueError("Non mescolare report versionati e non versionati.")
        if "crps_quantile_approx" in metrics:
            raise ValueError("Alias storico rimosso; scegliere wis oppure crps.")

        if section in ("overall", "macro_overall"):
            slice_dict = rep.get(section, {})
        else:
            sec_map = rep.get(section, {})
            if group is None:
                raise ValueError(
                    f"Per section='{section}' è necessario specificare 'group' "
                    f"(es. 'NDVI', 'step_1', 'Cfb')."
                )
            slice_dict = sec_map.get(group, {})

        row: dict[str, Any] = {
            "model": meta.get("model_name", "unknown"),
            "split": meta.get("split", "unknown"),
            "n_samples": slice_dict.get("n_samples", meta.get("n_samples", rep.get("n_samples", None))),
            "n_valid": slice_dict.get("n_valid"),
            "n_mase_valid": slice_dict.get("n_mase_valid"),
            "run_id": meta.get("run_id"),
            "metric_schema": schema,
            "forecast_kind": meta.get("forecast_kind"),
        }
        if include_window_counts:
            row["window_counts_schema"] = rep.get("window_counts_schema")
            row.update({field: slice_dict.get(field) for field in WINDOW_COUNT_FIELDS})
        for m_name in metrics:
            val = slice_dict.get(m_name, np.nan)
            row[m_name] = np.nan if val is None else val
        rows.append(row)

    df = pd.DataFrame(rows)
    if save_csv_path is not None:
        out_csv = Path(save_csv_path)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv, index=False)

    return df
