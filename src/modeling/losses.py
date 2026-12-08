from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from src.evaluation.report_metrics import QUANTILES


class MaskedPinballLoss(nn.Module):
    """
    Pinball Loss (Quantile Loss) differenziabile e mascherata per il training multi-orizzonte
    e multi-output su GreenEarthNet, pienamente coerente con `src.evaluation.report_metrics`.

    Caratteristiche principali:
      - Contratto shape: `y_pred` di shape (B, H, C, Q), `y_true` e `target_valid` di shape (B, H, C).
      - Autograd NaN-safe: sostituisce i target mascherati/NaN con `torch.where` prima della
        differenza `y_true - y_pred`, evitando gradienti `NaN` nel backward pass (`0.0 * NaN = NaN`).
      - Batch interamente mascherati: gestiti senza sincronizzazioni CPU-GPU e mantenendo il grafo
        computazionale attivo (così `.backward()` non va in errore).
      - Penalità opzionale anti-crossing: `crossing_weight * ReLU(q_k - q_{k+1})` per scoraggiare
        l'inversione dei quantili nelle teste lineari non vincolate.
      - Pesi opzionali per orizzonte (`horizon_weights`) e per indice (`target_weights`).
    """

    def __init__(
        self,
        quantiles: Sequence[float] = QUANTILES,
        crossing_weight: float = 0.0,
        crossing_on_valid_only: bool = False,
        horizon_weights: Sequence[float] | None = None,
        target_weights: Sequence[float] | None = None,
    ) -> None:
        super().__init__()

        q_arr = np.asarray(quantiles, dtype=np.float64)
        if q_arr.ndim != 1 or q_arr.size < 2:
            raise ValueError(f"Servono almeno 2 quantili in 1D, ricevuti: {quantiles}.")
        if not np.isfinite(q_arr).all() or np.any((q_arr <= 0.0) | (q_arr >= 1.0)):
            raise ValueError(f"Tutti i quantili devono essere in (0, 1), ricevuti: {quantiles}.")
        if np.any(np.diff(q_arr) <= 0.0):
            raise ValueError(f"I quantili devono essere strettamente crescenti, ricevuti: {quantiles}.")

        if not np.isfinite(crossing_weight) or crossing_weight < 0.0:
            raise ValueError(f"crossing_weight deve essere >= 0.0, ricevuto: {crossing_weight}.")

        self.crossing_weight = float(crossing_weight)
        self.crossing_on_valid_only = bool(crossing_on_valid_only)
        self.register_buffer("quantiles", torch.tensor(q_arr, dtype=torch.float32))

        self.register_buffer(
            "horizon_weights",
            self._parse_weights(horizon_weights, name="horizon_weights"),
        )
        self.register_buffer(
            "target_weights",
            self._parse_weights(target_weights, name="target_weights"),
        )

    @staticmethod
    def _parse_weights(
        weights: Sequence[float] | None,
        name: str,
    ) -> torch.Tensor | None:
        if weights is None:
            return None
        w_arr = np.asarray(weights, dtype=np.float32)
        if w_arr.ndim != 1 or w_arr.size == 0:
            raise ValueError(f"{name} deve essere una sequenza 1D non vuota.")
        if not np.all(np.isfinite(w_arr)) or np.any(w_arr < 0.0) or float(np.sum(w_arr)) <= 0.0:
            raise ValueError(f"{name} deve contenere pesi finiti, non negativi e con somma > 0.")
        return torch.tensor(w_arr, dtype=torch.float32)

    def forward(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        target_valid: torch.Tensor | None = None,
        return_components: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """
        Calcola la Pinball Loss mascherata (più eventuale penalità anti-crossing).

        Parametri:
          - y_pred:       tensore (B, H, C, Q) predetto dal modello (tipicamente in spazio arcsinh).
          - y_true:       tensore (B, H, C) dei target (es. `batch["target_norm"]`).
          - target_valid: tensore (B, H, C) opzionale (1.0/True = valido, 0.0/False = nuvoloso/mascherato).
          - return_components: se True, restituisce un dizionario con `loss`, `pinball_loss` e `crossing_penalty`.
        """
        if y_true.ndim != 3:
            raise ValueError(f"y_true deve avere shape (B, H, C), trovata {tuple(y_true.shape)}.")
        expected_pred_shape = (*y_true.shape, int(self.quantiles.numel()))
        if tuple(y_pred.shape) != expected_pred_shape:
            raise ValueError(
                f"y_pred deve avere shape {expected_pred_shape}, trovata {tuple(y_pred.shape)}."
            )

        if not torch.isfinite(y_pred).all():
            raise ValueError("Predizioni non finite nella loss.")
        y_true = y_true.to(device=y_pred.device, dtype=y_pred.dtype)

        if target_valid is not None:
            if tuple(target_valid.shape) != tuple(y_true.shape):
                raise ValueError(
                    f"target_valid deve avere shape {tuple(y_true.shape)}, "
                    f"trovata {tuple(target_valid.shape)}."
                )
            tv = target_valid.to(device=y_pred.device)
            valid_mask = (tv > 0.5) & torch.isfinite(y_true)
        else:
            valid_mask = torch.isfinite(y_true)

        # Sostituisce eventuali NaN/Inf in y_true PRIMA della sottrazione per proteggere il backward pass
        safe_y_true = torch.where(valid_mask, y_true, torch.zeros_like(y_true))

        # Pinball loss: max(q * (y - y_hat), (q - 1) * (y - y_hat))
        diff = safe_y_true.unsqueeze(-1) - y_pred  # (B, H, C, Q)
        q = self.quantiles.to(device=y_pred.device, dtype=y_pred.dtype).view(1, 1, 1, -1)
        pinball = torch.maximum(q * diff, (q - 1.0) * diff)
        pinball_per_elem = pinball.mean(dim=-1)  # (B, H, C)

        # Pesi combinati: maschera di validità * eventuali pesi per orizzonte e target
        weights = valid_mask.to(dtype=y_pred.dtype)
        if self.horizon_weights is not None:
            if int(self.horizon_weights.numel()) != y_true.shape[1]:
                raise ValueError(
                    f"horizon_weights ha lunghezza {int(self.horizon_weights.numel())}, "
                    f"ma H={y_true.shape[1]}."
                )
            hw = self.horizon_weights.to(device=y_pred.device, dtype=y_pred.dtype).view(1, -1, 1)
            weights = weights * hw

        if self.target_weights is not None:
            if int(self.target_weights.numel()) != y_true.shape[2]:
                raise ValueError(
                    f"target_weights ha lunghezza {int(self.target_weights.numel())}, "
                    f"ma C={y_true.shape[2]}."
                )
            tw = self.target_weights.to(device=y_pred.device, dtype=y_pred.dtype).view(1, 1, -1)
            weights = weights * tw

        denom = weights.sum()
        zero_attached = y_pred.sum() * 0.0
        safe_denom = torch.where(denom > 0.0, denom, torch.ones_like(denom))
        pinball_loss = torch.where(
            denom > 0.0,
            (pinball_per_elem * weights).sum() / safe_denom,
            zero_attached,
        )

        # Penalità differenziabile anti-crossing: ReLU(q_k - q_{k+1})
        if self.crossing_weight > 0.0:
            crossing = torch.relu(y_pred[..., :-1] - y_pred[..., 1:])  # (B, H, C, Q-1)
            if self.crossing_on_valid_only:
                c_elem = crossing.mean(dim=-1)
                c_weights = valid_mask.to(dtype=y_pred.dtype)
                c_denom = c_weights.sum()
                safe_c_denom = torch.where(c_denom > 0.0, c_denom, torch.ones_like(c_denom))
                crossing_penalty = torch.where(
                    c_denom > 0.0,
                    (c_elem * c_weights).sum() / safe_c_denom,
                    zero_attached,
                )
            else:
                crossing_penalty = crossing.mean()
        else:
            crossing_penalty = zero_attached

        total_loss = pinball_loss + self.crossing_weight * crossing_penalty

        if return_components:
            return {
                "loss": total_loss,
                "pinball_loss": pinball_loss,
                "crossing_penalty": crossing_penalty,
            }
        return total_loss

    def from_batch(
        self,
        y_pred: torch.Tensor,
        batch: Mapping[str, Any],
        target_key: str = "target_norm",
        valid_key: str = "target_valid",
        return_components: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """
        Helper per il loop di training: estrae direttamente target e maschera dal dizionario `batch`.
        """
        if target_key not in batch:
            raise KeyError(f"Chiave target '{target_key}' mancante nel batch.")
        y_true = batch[target_key]
        if valid_key not in batch or batch[valid_key] is None:
            raise ValueError("Maschera target_valid obbligatoria nel Data Contract.")
        target_valid = batch[valid_key]
        return self.forward(
            y_pred=y_pred,
            y_true=y_true,
            target_valid=target_valid,
            return_components=return_components,
        )


def info_nce(emb_a: torch.Tensor, emb_b: torch.Tensor, logit_scale: torch.Tensor,
             same_group: torch.Tensor | None = None) -> torch.Tensor:
    """InfoNCE simmetrica stile CLIP: la riga i di `emb_a` deve riconoscere la riga i di `emb_b`.

    - emb_a, emb_b: (N, D), coppie positive sulla diagonale; vengono normalizzate L2.
    - logit_scale: log(1/temperatura), scalare apprendibile (clamp a log(100) come in CLIP).
    - same_group: (N, N) bool opzionale; True fuori diagonale = falso negativo da escludere
      (es. finestre della stessa area). La diagonale resta sempre il positivo.
    Con meno di due coppie non c'e' contrasto: ritorna zero agganciato al grafo.
    """
    if emb_a.ndim != 2 or emb_a.shape != emb_b.shape:
        raise ValueError("InfoNCE: embedding con shape diverse o non 2D.")
    n = emb_a.shape[0]
    if n < 2:
        return emb_a.sum() * 0.0 + emb_b.sum() * 0.0 + logit_scale * 0.0
    a = nn.functional.normalize(emb_a, dim=-1)
    b = nn.functional.normalize(emb_b, dim=-1)
    logits = (a @ b.T) * logit_scale.clamp(max=math.log(100.0)).exp()
    if same_group is not None:
        if same_group.shape != (n, n):
            raise ValueError("InfoNCE: same_group deve avere shape (N, N).")
        eye = torch.eye(n, dtype=torch.bool, device=logits.device)
        logits = logits.masked_fill(same_group.to(logits.device) & ~eye, float("-inf"))
    labels = torch.arange(n, device=logits.device)
    return 0.5 * (nn.functional.cross_entropy(logits, labels) + nn.functional.cross_entropy(logits.T, labels))
