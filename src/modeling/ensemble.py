"""Ensemble convesso di quantili in scala originale (Vincentization)."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from src.config import QUANTILES
from src.preprocessing.contracts import validate_output

NAME = "ensemble"
SCHEME = "convex_raw_quantile_ensemble_v1"


def validate_weights(
    n_members: int,
    weights: Sequence[float] | None = None,
) -> tuple[float, ...]:
    """Valida e restituisce pesi convessi (non negativi, somma unitaria)."""
    if type(n_members) is not int or n_members < 2:
        raise ValueError(f"Un ensemble richiede almeno 2 membri, ricevuti: {n_members}.")
    if weights is None:
        return tuple(1.0 / n_members for _ in range(n_members))

    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1 or w.shape[0] != n_members:
        raise ValueError(
            f"Attesi {n_members} pesi 1D per l'ensemble, ricevuta shape {w.shape}."
        )
    if not np.isfinite(w).all() or np.any(w < 0.0):
        raise ValueError("I pesi dell'ensemble devono essere finiti e non negativi.")
    total = float(w.sum())
    if not np.isclose(total, 1.0, rtol=0.0, atol=1e-6):
        raise ValueError(f"I pesi dell'ensemble devono avere somma 1.0, trovata {total}.")
    w = w / total
    return tuple(float(v) for v in w)


def combine_raw_predictions(
    predictions: Sequence[np.ndarray | torch.Tensor],
    weights: Sequence[float] | None = None,
) -> np.ndarray | torch.Tensor:
    """Combina predizioni raw (N, 3, 3, 3) con media convessa sui quantili.

    Utility condivisa tra `EnsembleModel.forward()` e le verifiche offline su NPZ.
    """
    n_members = len(predictions)
    w = validate_weights(n_members, weights)

    if all(isinstance(p, torch.Tensor) for p in predictions):
        first = predictions[0]
        batch_size = int(first.shape[0])
        for p in predictions:
            if p.device != first.device or p.dtype != first.dtype:
                raise ValueError("I tensori dell'ensemble devono avere stesso device e dtype.")
            validate_output(p, batch_size, quantiles=QUANTILES)
        stacked = torch.stack(list(predictions), dim=0)  # (K, B, 3, 3, 3)
        w_t = torch.tensor(w, dtype=stacked.dtype, device=stacked.device).view(-1, 1, 1, 1, 1)
        combined = (stacked * w_t).sum(dim=0)
        validate_output(combined, batch_size, quantiles=QUANTILES)
        return combined

    arrays = [np.asarray(p, dtype=np.float64) for p in predictions]
    first_shape = arrays[0].shape
    if len(first_shape) != 4 or first_shape[1:] != (3, 3, len(QUANTILES)):
        raise ValueError(f"Shape predizioni raw non valida per l'ensemble: {first_shape}.")
    for arr in arrays:
        if arr.shape != first_shape:
            raise ValueError(f"Shape incoerenti tra membri dell'ensemble: {arr.shape} != {first_shape}.")
        if not np.isfinite(arr).all() or (np.diff(arr, axis=-1) < 0.0).any():
            raise ValueError("Predizioni di un membro non finite o con quantile crossing.")

    w_np = np.asarray(w, dtype=np.float64).reshape(-1, 1, 1, 1, 1)
    combined_np = (np.stack(arrays, axis=0) * w_np).sum(axis=0).astype(np.float32)
    if not np.isfinite(combined_np).all() or (np.diff(combined_np, axis=-1) < 0.0).any():
        raise ValueError("Output combinato dell'ensemble non finito o con quantile crossing.")
    return combined_np


class EnsembleModel(nn.Module):
    """Combina K modelli probabilistici mediando i quantili in scala originale.

    Compatibile con `evaluate_model`, `CalibratedModel` (che salta la
    denormalizzazione quando `output_is_normalized = False`) e con membri che
    usano ablation diverse (`mask_features` opera sempre su copie del batch).
    """

    name = NAME
    output_is_normalized = False
    forecast_kind = "probabilistic"

    def __init__(
        self,
        members: Sequence[nn.Module],
        scaler: Any | None = None,
        weights: Sequence[float] | None = None,
        *,
        name: str = NAME,
    ) -> None:
        super().__init__()
        if not isinstance(members, Sequence) or len(members) < 2:
            raise ValueError("EnsembleModel richiede una sequenza di almeno 2 modelli.")

        needs_scaler = False
        for idx, member in enumerate(members):
            if not isinstance(member, nn.Module):
                raise TypeError(f"Membro {idx} non è un nn.Module: {type(member).__name__}.")
            if not hasattr(member, "output_is_normalized"):
                raise ValueError(f"Membro {idx} privo dell'attributo obbligatorio 'output_is_normalized'.")
            if getattr(member, "forecast_kind", "probabilistic") != "probabilistic":
                raise ValueError(f"Membro {idx} è point-only: l'ensemble accetta solo modelli probabilistici.")
            needs_scaler = needs_scaler or bool(member.output_is_normalized)

        if needs_scaler and scaler is None:
            raise ValueError("Serve lo scaler condiviso per portare in scala raw i membri normalizzati.")

        w = validate_weights(len(members), weights)
        self.name = str(name)
        self.members = nn.ModuleList(members)
        self.scaler = scaler
        self.register_buffer("weights", torch.tensor(w, dtype=torch.float32))

    def forward(self, batch: Mapping[str, Any]) -> torch.Tensor:
        """Restituisce quantili raw validati di shape (B, 3, 3, 3)."""
        if "history_seq" in batch:
            batch_size: int | None = int(batch["history_seq"].shape[0])
        elif "last_clear_target_raw" in batch:
            batch_size = int(batch["last_clear_target_raw"].shape[0])
        else:
            batch_size = None

        raw_preds: list[torch.Tensor] = []
        for member in self.members:
            pred = member(batch)
            if not isinstance(pred, torch.Tensor):
                raise TypeError(f"Il membro {type(member).__name__} non ha restituito un torch.Tensor.")
            if batch_size is None:
                batch_size = int(pred.shape[0])
            validate_output(pred, batch_size, quantiles=QUANTILES)
            if bool(member.output_is_normalized):
                pred = self.scaler.inverse_transform_target(pred, target_axis=-2)
                validate_output(pred, batch_size, quantiles=QUANTILES)
            raw_preds.append(pred)

        stacked = torch.stack(raw_preds, dim=0)  # (K, B, 3, 3, 3)
        w = self.weights.to(device=stacked.device, dtype=stacked.dtype).view(-1, 1, 1, 1, 1)
        out = (stacked * w).sum(dim=0)
        validate_output(out, batch_size, quantiles=QUANTILES)
        return out