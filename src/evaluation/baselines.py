from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence, Union

import numpy as np
import torch
from torch import nn
from src.preprocessing.contracts import require_fit_loader, supervised_mask
from src.evaluation.report_metrics import _validate_quantiles

# Fallback autonomo per lavorare sul branch 'evaluation' prima del merge con 'preprocessing'
try:
    from src.config import (
        FORECAST_CLEAR_SKY_STEPS,
        OFFICIAL_TRAIN_SCALER_STATS,
        QUANTILES,
        TARGET_NAMES,
    )
except ImportError:
    FORECAST_CLEAR_SKY_STEPS = 3
    QUANTILES = (0.1, 0.5, 0.9)
    TARGET_NAMES = [
        "avg_NDVI_clear_sky",
        "avg_GNDVI_clear_sky",
        "avg_EVI_clear_sky",
    ]
    OFFICIAL_TRAIN_SCALER_STATS = {
        "target_mean": [
            0.4458666443824768,
            0.4958736300468445,
            0.32210686802864075,
        ],
    }

DEFAULT_TARGET_MEAN = tuple(float(v) for v in OFFICIAL_TRAIN_SCALER_STATS["target_mean"])


def _to_numpy_float64(arr: Any) -> np.ndarray:
    """Converte in sicurezza Tensor, ndarray o liste in np.ndarray float64."""
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    return np.asarray(arr, dtype=np.float64)


class DeterministicPersistenceBaseline(nn.Module):
    """
    Baseline di persistenza deterministica: ripete l'ultimo valore clear-sky osservato
    su tutti gli orizzonti futuri. Gli slot Q=3 identici sono solo trasporto;
    l'evaluator li riduce a Q=1 prima del calcolo delle metriche.

    RelMAE = 1 sul supporto comune se il denominatore e' definito.
    MASE docente puo' differire quando manca un anchor.
    """

    forecast_kind = "point_only"

    def __init__(
        self,
        n_steps: int = FORECAST_CLEAR_SKY_STEPS,
        n_targets: int = len(TARGET_NAMES),
        quantiles: Sequence[float] = QUANTILES,
        use_normalized_space: bool = False,
        fallback_values: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        self.n_steps = int(n_steps)
        self.n_targets = int(n_targets)
        self.quantiles = tuple(float(q) for q in quantiles)
        _validate_quantiles(self.quantiles)
        self.n_quantiles = len(self.quantiles)
        self.output_is_normalized = bool(use_normalized_space)

        if fallback_values is None:
            fb = [0.0] * self.n_targets if self.output_is_normalized else list(DEFAULT_TARGET_MEAN[: self.n_targets])
        else:
            fb = [float(v) for v in fallback_values]

        if len(fb) != self.n_targets or not np.isfinite(fb).all():
            raise ValueError(
                f"fallback_values deve avere lunghezza {self.n_targets}, trovata {len(fb)}."
            )

        self.register_buffer("fallback_values", torch.tensor(fb, dtype=torch.float32))

    def forward(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """
        Restituisce predizioni di shape (B, n_steps, n_targets, n_quantiles).
        """
        key = "last_clear_target_norm" if self.output_is_normalized else "last_clear_target_raw"
        if key not in batch:
            raise KeyError(f"Chiave '{key}' mancante nel batch fornito alla baseline.")

        last_val = batch[key]
        if last_val.ndim != 2 or last_val.shape[1] != self.n_targets:
            raise ValueError(
                f"'{key}' deve avere shape (B, {self.n_targets}), trovata {tuple(last_val.shape)}."
            )

        fb = self.fallback_values.to(device=last_val.device, dtype=last_val.dtype).unsqueeze(0)
        available = torch.isfinite(last_val)
        if self.output_is_normalized:
            available = available & torch.isfinite(batch["last_clear_target_raw"])
        clean_last = torch.where(available, last_val, fb)

        # (B, C) -> (B, H, C, Q)
        return (
            clean_last[:, None, :, None]
            .expand(-1, self.n_steps, -1, self.n_quantiles)
            .contiguous()
        )


class ProbabilisticPersistenceBaseline(nn.Module):
    """
    Baseline di persistenza probabilistica empirica in scala originale:
      y_hat(t + h, c, q) = y_last(c) + Quantile_q(y_train(t + h, c) - y_last_train(c))

    Stima i quantili empirici dei residui sul training set per ciascuna coppia
    (orizzonte, indice), fornendo un riferimento calibrato per Pinball Loss, CRPS e PICP.
    """

    def __init__(
        self,
        n_steps: int = FORECAST_CLEAR_SKY_STEPS,
        n_targets: int = len(TARGET_NAMES),
        quantiles: Sequence[float] = QUANTILES,
        fallback_values: Sequence[float] | None = None,
    ) -> None:
        super().__init__()
        self.n_steps = int(n_steps)
        self.n_targets = int(n_targets)
        self.quantiles = tuple(float(q) for q in quantiles)
        _validate_quantiles(self.quantiles)
        self.n_quantiles = len(self.quantiles)
        self.output_is_normalized = False
        self.is_fitted = False
        self.n_fit_samples = 0
        self.fit_provenance = None
        self.residual_counts = None

        q_arr = np.asarray(self.quantiles, dtype=np.float64)
        if q_arr.ndim != 1 or q_arr.size < 2 or np.any(np.diff(q_arr) <= 0.0):
            raise ValueError(f"I quantili devono essere strettamente crescenti, ricevuti: {quantiles}.")

        fb = list(DEFAULT_TARGET_MEAN[: self.n_targets]) if fallback_values is None else [float(v) for v in fallback_values]
        if len(fb) != self.n_targets or not np.isfinite(fb).all():
            raise ValueError(
                f"fallback_values deve avere lunghezza {self.n_targets}, trovata {len(fb)}."
            )

        self.register_buffer("fallback_values", torch.tensor(fb, dtype=torch.float32))
        self.register_buffer(
            "residual_quantiles",
            torch.zeros((self.n_steps, self.n_targets, self.n_quantiles), dtype=torch.float32),
        )

    def fit(
        self,
        dataloader: Iterable[Mapping[str, Any]],
        max_batches: int | None = None,
    ) -> "ProbabilisticPersistenceBaseline":
        """
        Calcola i quantili empirici dei residui (target_raw - last_clear_target_raw)
        su tutte le finestre valide del dataloader di training.
        """
        if max_batches is not None:
            raise ValueError("Per limitare il fit usare un Subset esplicito, non max_batches.")
        provenance = require_fit_loader(dataloader)
        seen_ids = []
        buckets: list[list[list[np.ndarray]]] = [
            [[] for _ in range(self.n_targets)] for _ in range(self.n_steps)
        ]
        total_samples = 0

        for batch_idx, batch in enumerate(dataloader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            target_raw = _to_numpy_float64(batch["target_raw"])                 # (B, H, C)
            last_raw = _to_numpy_float64(batch["last_clear_target_raw"])        # (B, C)

            if target_raw.ndim != 3 or target_raw.shape[1:] != (self.n_steps, self.n_targets):
                raise ValueError(
                    f"target_raw deve avere shape (B, {self.n_steps}, {self.n_targets}), "
                    f"trovata {target_raw.shape}."
                )
            if last_raw.shape != (target_raw.shape[0], self.n_targets):
                raise ValueError(
                    f"last_clear_target_raw deve avere shape {(target_raw.shape[0], self.n_targets)}, "
                    f"trovata {last_raw.shape}."
                )

            tv = _to_numpy_float64(supervised_mask(batch, key="target_raw")) > 0.5
            ids = batch.get("sample_ids")
            if ids is None or len(ids) != len(target_raw):
                raise ValueError("Il fit della baseline richiede gli ID dei batch (make_loader).")
            seen_ids.extend(str(s) for s in ids)

            valid = tv & np.isfinite(target_raw) & np.isfinite(last_raw[:, None, :])
            residuals = target_raw - last_raw[:, None, :]
            total_samples += int(target_raw.shape[0])

            for h in range(self.n_steps):
                for c in range(self.n_targets):
                    mask_hc = valid[:, h, c]
                    if np.any(mask_hc):
                        buckets[h][c].append(residuals[mask_hc, h, c])

        if total_samples == 0:
            raise ValueError(
                "Impossibile eseguire fit(): il dataloader non ha restituito alcun campione."
            )

        has_any_valid = any(
            buckets[h][c]
            for h in range(self.n_steps)
            for c in range(self.n_targets)
        )
        if not has_any_valid:
            raise ValueError(
                "Impossibile eseguire fit(): nessun residuo valido trovato nel dataloader "
                "(verifica 'target_valid', 'target_raw' e 'last_clear_target_raw')."
            )

        fingerprint = hashlib.sha256("".join(s + "\n" for s in seen_ids).encode()).hexdigest()
        if total_samples != provenance["n_windows"] or fingerprint != provenance["ids_sha256"]:
            raise ValueError("Fit baseline: usare tutti gli ID selezionati una sola volta, in ordine.")
        counts = np.zeros((self.n_steps, self.n_targets), dtype=np.int64)
        rq = np.zeros((self.n_steps, self.n_targets, self.n_quantiles), dtype=np.float32)
        for h in range(self.n_steps):
            for c in range(self.n_targets):
                if not buckets[h][c]:
                    raise ValueError(f"Nessun residuo valido: step {h+1}, indice {c}.")
                all_res = np.concatenate(buckets[h][c], axis=0)
                counts[h, c] = len(all_res)
                rq[h, c] = np.quantile(all_res, self.quantiles).astype(np.float32)

        self.residual_quantiles.copy_(
            torch.as_tensor(rq, dtype=self.residual_quantiles.dtype, device=self.residual_quantiles.device)
        )
        self.n_fit_samples = total_samples
        self.fit_provenance = provenance
        self.residual_counts = counts.tolist()
        self.is_fitted = True
        return self

    def forward(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """
        Restituisce predizioni in scala originale di shape (B, n_steps, n_targets, n_quantiles).
        """
        if not self.is_fitted:
            raise RuntimeError(
                "ProbabilisticPersistenceBaseline non è stata addestrata: chiama .fit(train_loader) "
                "o .load(path) prima dell'inferenza."
            )

        if "last_clear_target_raw" not in batch:
            raise KeyError("Chiave 'last_clear_target_raw' mancante nel batch.")

        last_raw = batch["last_clear_target_raw"]
        if last_raw.ndim != 2 or last_raw.shape[1] != self.n_targets:
            raise ValueError(
                f"'last_clear_target_raw' deve avere shape (B, {self.n_targets}), "
                f"trovata {tuple(last_raw.shape)}."
            )

        fb = self.fallback_values.to(device=last_raw.device, dtype=last_raw.dtype).unsqueeze(0)
        clean_last = torch.where(torch.isfinite(last_raw), last_raw, fb)
        rq = self.residual_quantiles.to(device=last_raw.device, dtype=last_raw.dtype)

        # (B, 1, C, 1) + (1, H, C, Q) -> (B, H, C, Q)
        return clean_last[:, None, :, None] + rq.unsqueeze(0)

    def to_dict(self) -> dict[str, Any]:
        """Serializza i parametri stimati della baseline in un dizionario JSON-safe."""
        return {
            "n_steps": self.n_steps,
            "n_targets": self.n_targets,
            "quantiles": list(self.quantiles),
            "fallback_values": self.fallback_values.detach().cpu().tolist(),
            "residual_quantiles": self.residual_quantiles.detach().cpu().tolist(),
            "n_fit_samples": self.n_fit_samples,
            "fit_provenance": self.fit_provenance,
            "residual_counts": self.residual_counts,
            "is_fitted": self.is_fitted,
        }

    def save(self, path: Union[str, Path]) -> Path:
        """Salva i quantili empirici stimati su disco in formato JSON."""
        if not self.is_fitted:
            raise RuntimeError("Impossibile salvare una baseline non ancora fittata.")
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        return out_path

    @classmethod
    def load(cls, path: Union[str, Path]) -> "ProbabilisticPersistenceBaseline":
        """Ricostruisce una ProbabilisticPersistenceBaseline salvata su disco."""
        in_path = Path(path)
        if not in_path.exists():
            raise FileNotFoundError(f"File baseline non trovato: {in_path}")
        with open(in_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        model = cls(
            n_steps=int(data["n_steps"]),
            n_targets=int(data["n_targets"]),
            quantiles=data["quantiles"],
            fallback_values=data["fallback_values"],
        )
        rq = torch.tensor(data["residual_quantiles"], dtype=torch.float32)
        if tuple(rq.shape) != (model.n_steps, model.n_targets, model.n_quantiles):
            raise ValueError(
                f"Shape residual_quantiles incoerente nel file {in_path}: trovata {tuple(rq.shape)}."
            )
        if not torch.isfinite(rq).all() or (rq[..., :-1] > rq[..., 1:]).any():
            raise ValueError("Quantili della baseline non validi.")
        model.fit_provenance = data["fit_provenance"]
        model.residual_counts = data["residual_counts"]
        counts = np.asarray(model.residual_counts)
        if (counts.shape != (model.n_steps, model.n_targets) or not np.isfinite(counts).all()
                or np.any(counts <= 0) or not model.fit_provenance
                or model.fit_provenance.get("split") != "train"):
            raise ValueError("Provenienza o conteggi della baseline non validi.")
        model.residual_quantiles.copy_(rq)
        model.n_fit_samples = int(data.get("n_fit_samples", 0))
        model.is_fitted = bool(data.get("is_fitted", True))
        return model
