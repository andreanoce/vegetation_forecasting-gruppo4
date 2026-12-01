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
try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

from src.Eval.losses import MaskedPinballLoss
from src.Eval.metrics import (
    CLIMATE_CLASSES,
    QUANTILES,
    TARGET_NAMES,
    compute_all_metrics,
)

DEFAULT_SUMMARY_METRICS = (
    "rmse",
    "mae",
    "wmape",
    "mase",
    "pinball_loss",
    "crps",
    "picp",
    "mpiw",
    "quantile_crossing_rate",
)
TARGET_LEAKAGE_KEYS = ("target", "target_raw", "target_norm", "target_valid")
MEDIAN = QUANTILES.index(0.5)


def _to_numpy(arr: Any, dtype: Any | None = None) -> np.ndarray:
    """Converte in sicurezza PyTorch Tensor, ndarray o liste in np.ndarray."""
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    return np.asarray(arr, dtype=dtype) if dtype is not None else np.asarray(arr)


def _move_batch_to_device(
    batch: Mapping[str, Any],
    device: torch.device,
    exclude_keys: Sequence[str] = (),
) -> dict[str, Any]:
    """
    Sposta su 'device' tutti i tensori PyTorch del batch, escludendo eventuali
    chiavi (es. target futuri) per prevenire data leakage durante l'inferenza.
    """
    excluded = set(exclude_keys)
    moved: dict[str, Any] = {}
    for key, val in batch.items():
        if key in excluded:
            continue
        if isinstance(val, torch.Tensor):
            moved[key] = val.to(device, non_blocking=(device.type == "cuda"))
        else:
            moved[key] = val
    return moved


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
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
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
) -> dict[str, Any]:
    """
    Esegue l'inferenza di un qualsiasi modello conforme al contratto `model(batch) -> (B, H, C, Q)`
    e calcola il report completo delle metriche in scala originale.

    Parametri principali:
      - model: nn.Module o callable che accetta il dizionario 'batch' e restituisce (B, 3, 3, 3).
      - dataloader: DataLoader (o iterabile di batch) con almeno 'target_raw'.
      - scaler: istanza di ArcsinhScaler (o oggetto con metodo `inverse_transform_target`).
                Richiesto solo quando `output_is_normalized` è True.
      - output_is_normalized: se None, legge `getattr(model, "output_is_normalized", True)`.
                              Le reti neurali predicono nello spazio arcsinh (True),
                              le baseline in scala originale espongono False.
      - return_predictions: se True, allega al dizionario la chiave 'predictions' con gli array
                            NumPy aggregati (utili per plots.py).
    """
    torch_device = torch.device(device)
    resolved_model_name = model_name or getattr(model, "name", None) or model.__class__.__name__

    if output_is_normalized is None:
        is_normalized = bool(getattr(model, "output_is_normalized", True))
    else:
        is_normalized = bool(output_is_normalized)

    if is_normalized and scaler is None:
        raise ValueError(
            "Il modello produce predizioni normalizzate (output_is_normalized=True), "
            "ma 'scaler' è None. Passa un'istanza di ArcsinhScaler oppure imposta "
            "output_is_normalized=False se il modello predice già in scala originale."
        )

    is_module = isinstance(model, nn.Module)
    was_training = model.training if is_module else False
    if is_module:
        model.to(torch_device)
        model.eval()

    preds_list: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []
    valid_list: list[np.ndarray] = []
    last_clear_list: list[np.ndarray] = []
    climate_list: list[np.ndarray] = []
    spatial_list: list[np.ndarray] = []

    has_target_valid: bool | None = None
    has_last_clear: bool | None = None
    has_climate: bool | None = None
    has_spatial: bool | None = None

    iterator: Iterable[Mapping[str, Any]] = (
        tqdm(dataloader, desc=f"Eval [{resolved_model_name} | {split_name}]", leave=False)
        if (show_progress and tqdm is not None)
        else dataloader
    )

    t0 = time.perf_counter()
    try:
        with torch.inference_mode():
            for batch_idx, batch in enumerate(iterator):
                if max_batches is not None and batch_idx >= max_batches:
                    break

                if "target_raw" not in batch:
                    raise KeyError("Chiave obbligatoria 'target_raw' mancante nel batch.")

                batch_dev = _move_batch_to_device(
                    batch,
                    torch_device,
                    exclude_keys=TARGET_LEAKAGE_KEYS,
                )
                raw_out = model(batch_dev)

                if not isinstance(raw_out, torch.Tensor):
                    raw_out = torch.as_tensor(raw_out, dtype=torch.float32, device=torch_device)

                target_raw_np = _to_numpy(batch["target_raw"], dtype=np.float32)
                if target_raw_np.ndim != 3:
                    raise ValueError(
                        f"target_raw deve avere shape (B, H, C), trovata {target_raw_np.shape}."
                    )

                expected_shape = (*target_raw_np.shape, len(quantiles))
                if tuple(raw_out.shape) != expected_shape:
                    raise ValueError(
                        f"Output di '{resolved_model_name}' con shape errata: "
                        f"attesa {expected_shape}, trovata {tuple(raw_out.shape)}."
                    )

                if not torch.isfinite(raw_out).all():
                    raise ValueError(
                        f"Rilevati valori NaN o Inf nelle predizioni di '{resolved_model_name}' "
                        f"al batch {batch_idx}."
                    )

                if is_normalized:
                    preds_raw = scaler.inverse_transform_target(raw_out, target_axis=-2)
                else:
                    preds_raw = raw_out

                preds_np = _to_numpy(preds_raw, dtype=np.float32)
                if not np.isfinite(preds_np).all():
                    raise ValueError(
                        f"Rilevati valori NaN o Inf dopo l'inversa dello scaler al batch {batch_idx}."
                    )

                preds_list.append(preds_np)
                targets_list.append(target_raw_np)

                if batch_idx == 0:
                    has_target_valid = ("target_valid" in batch) and (batch["target_valid"] is not None)
                    has_last_clear = (
                        ("last_clear_target_raw" in batch)
                        and (batch["last_clear_target_raw"] is not None)
                    )
                    has_climate = ("climate_idx" in batch) and (batch["climate_idx"] is not None)
                    has_spatial = ("is_spatial_val" in batch) and (batch["is_spatial_val"] is not None)

                if has_target_valid:
                    valid_list.append(_to_numpy(batch["target_valid"], dtype=np.float32))
                if has_last_clear:
                    last_clear_list.append(_to_numpy(batch["last_clear_target_raw"], dtype=np.float32))
                if has_climate:
                    climate_list.append(_to_numpy(batch["climate_idx"], dtype=np.int64))
                if has_spatial:
                    spatial_list.append(_to_numpy(batch["is_spatial_val"], dtype=bool))
    finally:
        if is_module and was_training:
            model.train()

    elapsed_sec = time.perf_counter() - t0
    if not preds_list:
        raise ValueError(
            f"Il dataloader per split='{split_name}' non ha restituito alcun batch."
        )

    y_pred = np.concatenate(preds_list, axis=0)
    y_true = np.concatenate(targets_list, axis=0)
    target_valid = np.concatenate(valid_list, axis=0) if valid_list else None
    last_clear_raw = np.concatenate(last_clear_list, axis=0) if last_clear_list else None
    climate_idx = np.concatenate(climate_list, axis=0) if climate_list else None
    is_spatial_val = np.concatenate(spatial_list, axis=0) if spatial_list else None

    report = compute_all_metrics(
        y_true=y_true,
        y_pred=y_pred,
        target_valid=target_valid,
        last_clear_raw=last_clear_raw,
        climate_idx=climate_idx,
        is_spatial_val=is_spatial_val,
        quantiles=quantiles,
        target_names=target_names,
        climate_classes=climate_classes,
    )

    n_samples = int(y_true.shape[0])
    report["metadata"] = {
        "model_name": resolved_model_name,
        "split": split_name,
        "device": str(torch_device),
        "output_is_normalized": is_normalized,
        "n_samples": n_samples,
        "elapsed_sec": round(elapsed_sec, 4),
        "samples_per_sec": round(n_samples / max(elapsed_sec, 1e-9), 2),
    }

    if return_predictions:
        preds_bundle: dict[str, np.ndarray] = {
            "y_pred": y_pred,
            "y_true": y_true,
        }
        if target_valid is not None:
            preds_bundle["target_valid"] = target_valid
        if last_clear_raw is not None:
            preds_bundle["last_clear_target_raw"] = last_clear_raw
        if climate_idx is not None:
            preds_bundle["climate_idx"] = climate_idx
        if is_spatial_val is not None:
            preds_bundle["is_spatial_val"] = is_spatial_val
        report["predictions"] = preds_bundle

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
        }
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

    return pd.DataFrame(rows)


def print_metrics_summary(
    report: Mapping[str, Any],
    show_climate: bool = False,
) -> None:
    """Stampa a terminale un riepilogo ordinato delle metriche principali."""
    meta = report.get("metadata", {})
    model_name = meta.get("model_name", "Model")
    split_name = meta.get("split", "split")
    n_samples = meta.get("n_samples", report.get("n_samples", 0))
    elapsed = meta.get("elapsed_sec")
    time_str = f" | {elapsed:.2f}s" if isinstance(elapsed, (int, float)) else ""

    header = f"Evaluation Summary: {model_name} on '{split_name}' (N={n_samples}{time_str})"
    line = "=" * max(len(header), 92)
    print(f"\n{line}\n{header}\n{line}")

    cols = ("rmse", "mae", "wmape", "mase", "pinball_loss", "crps", "picp", "mpiw", "quantile_crossing_rate")
    col_labels = ("RMSE", "MAE", "WMAPE", "MASE", "Pinball", "CRPS", "PICP", "MPIW", "Cross")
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

    print(f"{line}\n")


def save_evaluation_results(
    report: Mapping[str, Any],
    output_dir: Union[str, Path],
    prefix: str | None = None,
    save_predictions: bool = False,
) -> dict[str, Path]:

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

    json_payload = {k: v for k, v in report.items() if k != "predictions"}
    json_path = out_dir / f"{safe_prefix}_metrics.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(_sanitize_for_json(json_payload), f, indent=2)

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

    for item in reports:
        rep = load_evaluation_report(item) if isinstance(item, (str, Path)) else item
        meta = rep.get("metadata", {})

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
            "n_samples": meta.get("n_samples", rep.get("n_samples", None)),
        }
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


# --------------------------------------------------------------------------- #
# Supporto ai modelli: loss di validazione, calibrazione degli intervalli, checkpoint
# --------------------------------------------------------------------------- #
def _normalize_quantiles(q_raw: np.ndarray, scaler) -> torch.Tensor:
    """(N, 3 passi, 3 indici, Q) in scala originale -> scala normalizzata dei target."""
    q = scaler.normalize_targets(np.swapaxes(q_raw, -1, -2))
    return torch.from_numpy(np.swapaxes(q, -1, -2))


def evaluate_with_loss(model, loader, device, scaler, model_name: str | None = None,
                       split_name: str = "val_interna", keep_predictions: bool = False) -> dict:
    """Report di evaluate_model (scala originale), con in piu' report["loss"]: pinball in scala
    normalizzata, la stessa del training, per early stopping e scheduler."""
    report = evaluate_model(model, loader, scaler=scaler, device=device, model_name=model_name,
                            split_name=split_name, return_predictions=True)
    p = report["predictions"]
    report["loss"] = float(MaskedPinballLoss()(
        _normalize_quantiles(p["y_pred"], scaler),
        torch.from_numpy(scaler.normalize_targets(p["y_true"])),
        torch.from_numpy(p["target_valid"])))
    if not keep_predictions:
        del report["predictions"]
    return report


def format_short(report: dict) -> str:
    """Riga breve per il log di training (media sui 3 indici)."""
    m = report["macro_overall"]
    return (f"RMSE {m['rmse']:.4f} MASE {m['mase']:.3f} CRPS {m['crps']:.4f} "
            f"PICP {m['picp']:.3f}")


def fit_interval_scale(predictions: dict) -> np.ndarray:
    """(3,) un fattore k per indice. Per ogni target si misura quanto dista dalla mediana in
    unita' di semi-intervallo (dal suo lato): il target e' coperto se la distanza e' <= k,
    quindi il k che copre l'80% dei target e' il quantile 0.80 delle distanze.
    `predictions` e' report["predictions"] di una valutazione NON calibrata."""
    y, q = predictions["y_true"].astype(np.float64), predictions["y_pred"].astype(np.float64)
    valid = (predictions["target_valid"] > 0.5) & np.isfinite(y)
    med = q[..., MEDIAN]
    half = np.where(y >= med, q[..., -1] - med, med - q[..., 0])
    score = np.abs(y - med) / np.maximum(half, 1e-9)
    coverage = QUANTILES[-1] - QUANTILES[0]
    return np.array([np.quantile(score[..., c][valid[..., c]], coverage)
                     for c in range(y.shape[-1])])


class CalibratedModel(nn.Module):
    """Allarga / stringe gli intervalli attorno alla mediana di un fattore k per indice.
    Predice gia' in scala originale: evaluate_model lo capisce da output_is_normalized."""

    output_is_normalized = False

    def __init__(self, model: nn.Module, scaler, interval_scale):
        super().__init__()
        self.model, self.scaler = model, scaler
        k = torch.as_tensor(np.asarray(interval_scale), dtype=torch.float32)
        self.register_buffer("k", k.view(1, 1, -1, 1))

    def forward(self, batch: dict) -> torch.Tensor:
        q = self.scaler.inverse_transform_target(self.model(batch), target_axis=-2)
        med = q[..., MEDIAN:MEDIAN + 1]
        return med + (q - med) * self.k


def load_trained(module, path: Path, feature_names, scaler, device):
    """Ritorna (modello, checkpoint). Il checkpoint contiene gli iperparametri ("args") e, se
    calibrato, i fattori k ("interval_scale")."""
    ck = torch.load(path, map_location=device)
    if ck.get("name", module.NAME) != module.NAME:
        raise SystemExit(f"{path} e' un checkpoint di '{ck['name']}', non di '{module.NAME}'")
    model = module.build_model(feature_names, scaler, ck["args"]).to(device)
    model.load_state_dict(ck["model"])
    return model, ck
