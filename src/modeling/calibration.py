from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from src.config import TARGET_NAMES, QUANTILES
from src.preprocessing.contracts import validate_output

SCHEME = "empirical_raw_interval_scale_v1"
NOMINAL = .8


def fit_interval_scale(predictions):
    """Stima i fattori di scala degli intervalli per la copertura nominale."""
    p = np.asarray(predictions["y_pred"], dtype=np.float64)
    y = np.asarray(predictions["y_true"], dtype=np.float64)
    mask = np.asarray(predictions["target_valid"])
    if y.ndim != 3 or y.shape[1:] != (3, 3) or p.shape != (*y.shape, 3) or mask.shape != y.shape:
        raise ValueError("Shape delle predizioni/etichette di calibration non valida.")
    if not np.isin(mask, [0, 1]).all() or not np.isfinite(y[mask.astype(bool)]).all():
        raise ValueError("Maschera o target validi non finiti.")
    if not np.isfinite(p).all() or (np.diff(p, axis=-1) < 0).any():
        raise ValueError("Predizioni non finite o crossing.")
    factors, counts = [], []
    for j in range(len(TARGET_NAMES)):
        valid = mask[..., j].astype(bool)
        lo, med, hi = (p[..., j, q][valid] for q in range(3))
        obs = y[..., j][valid]
        if not len(obs) or np.any(med <= lo) or np.any(hi <= med):
            raise ValueError(f"{TARGET_NAMES[j]}: target assenti o semilarghezze nulle.")
        score = np.maximum(0., np.maximum((med-obs)/(med-lo), (obs-med)/(hi-med)))
        n = len(score)
        rank = (4*n + 4) // 5  # ceil(0.8*n) senza arrotondamento floating point
        k = float(np.partition(score, rank-1)[rank-1])
        if not math.isfinite(k) or k > np.finfo(np.float32).max:
            raise ValueError("Fattore di calibration non rappresentabile.")
        # Arrotondamento verso l'alto per evitare di ridurre il quantile empirico.
        k32 = np.float32(k)
        if float(k32) < k:
            k32 = np.nextafter(k32, np.float32(np.inf))
        factors.append(float(k32)); counts.append(int(n))
    return factors, counts


def scale_intervals(pred, factors):
    """Allarga o stringe gli intervalli attorno alla mediana."""
    validate_output(pred, pred.shape[0])
    k = torch.as_tensor(factors, dtype=pred.dtype, device=pred.device)
    if k.shape != (3,) or not torch.isfinite(k).all() or (k < 0).any():
        raise ValueError("Tre fattori finiti e non negativi richiesti.")
    lo, med, hi = pred.unbind(-1)
    low = torch.where(k == 1, lo, med - k * (med-lo))
    high = torch.where(k == 1, hi, med + k * (hi-med))
    out = torch.stack((low, med, high), dim=-1)
    validate_output(out, pred.shape[0])
    return out


class CalibratedModel(nn.Module):
    """Modello che applica la calibrazione degli intervalli alle predizioni."""
    output_is_normalized = False

    def __init__(self, model, scaler, factors):
        """Salva modello, scaler e fattori di calibrazione."""
        super().__init__()
        self.model = model
        self.scaler = scaler
        k = torch.as_tensor(factors, dtype=torch.float32)
        if k.shape != (3,) or not torch.isfinite(k).all() or (k < 0).any():
            raise ValueError("Fattori di calibration non validi.")
        self.register_buffer("factors", k)
        self.name = f"{getattr(model, 'name', 'model')}_calibrated"

    def forward(self, batch):
        """Predizione in scala originale con intervalli calibrati."""
        pred = self.model(batch)
        if self.model.output_is_normalized:
            pred = self.scaler.inverse_transform_target(pred, target_axis=-2)
        return scale_intervals(pred, self.factors)


def wrap_checkpoint(model, scaler, ck):
    """Avvolge il modello con la calibrazione salvata nel checkpoint, se presente."""
    record = ck.get("calibration")
    if record is None:
        return model
    if (record.get("scheme") != SCHEME or record.get("scale") != "raw" or
            record.get("nominal") != NOMINAL or record.get("target_names") != list(TARGET_NAMES) or
            record.get("quantiles") != list(QUANTILES)):
        raise ValueError("Schema di calibration del checkpoint incompatibile.")
    if (not ck["provenance"].get("calibration_reserved") or
            record.get("fit") != ck["provenance"]["calibration_reserved"]):
        raise ValueError("Provenienza della calibration incompatibile.")
    counts = record.get("n_valid", [])
    if len(counts) != 3 or any(type(n) is not int or n <= 0 for n in counts):
        raise ValueError("Conteggi di calibration non validi.")
    return CalibratedModel(model, scaler, record["factors"])
