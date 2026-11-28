import json
from pathlib import Path
from typing import Any, Union

import numpy as np
import torch

from src.config import OFFICIAL_TRAIN_SCALER_STATS, TRAIN_SCALER_PATH

ArrayOrTensor = Union[np.ndarray, torch.Tensor]

# Limite difensivo nello spazio arcsinh per evitare overflow di sinh() in float32 (|x| > 88.7)
MAX_ARCSINH_MAGNITUDE = 15.0


class ArcsinhScaler:
    """
    Implementa la normalizzazione ufficiale 'standardization_arcsinh' usando
    esclusivamente le statistiche calcolate sullo split di train (scaler.json):
        1. z = (x - mean) / sqrt(var + eps)
        2. y = arcsinh(z)

    Inversa (per riportare target e predizioni dei quantili alla scala originale):
        x = sinh(y) * sqrt(var + eps) + mean

    - Se scaler_path è None (default): carica TRAIN_SCALER_PATH se presente sul disco,
      altrimenti usa il fallback integrato OFFICIAL_TRAIN_SCALER_STATS (utile all'esame).
    - Se scaler_path è passato esplicitamente ma non esiste: solleva FileNotFoundError.
    """

    def __init__(
        self,
        scaler_path: Union[str, Path, None] = None,
        stats_dict: dict[str, Any] | None = None,
    ):
        if stats_dict is not None:
            data = stats_dict
        elif scaler_path is not None:
            p = Path(scaler_path)
            if not p.exists():
                raise FileNotFoundError(f"File scaler.json non trovato nel percorso specificato: {p}")
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
        else:
            if TRAIN_SCALER_PATH.exists():
                with open(TRAIN_SCALER_PATH, "r", encoding="utf-8") as f:
                    data = json.load(f)
            else:
                data = OFFICIAL_TRAIN_SCALER_STATS

        self.mode = data.get("mode", "standardization_arcsinh")
        self.eps = float(data.get("eps", 1e-5))

        # Statistiche delle 21 feature: shape (21,)
        self.feature_mean = np.array(data["mean"], dtype=np.float32)
        self.feature_var = np.array(data["var"], dtype=np.float32)
        self.feature_std = np.sqrt(self.feature_var + self.eps).astype(np.float32)

        # Statistiche dei 3 target (NDVI, GNDVI, EVI): shape (3,)
        self.target_mean = np.array(data["target_mean"], dtype=np.float32)
        self.target_var = np.array(data["target_var"], dtype=np.float32)
        self.target_std = np.sqrt(self.target_var + self.eps).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        """Esporta le statistiche dello scaler in un dizionario serializzabile (es. dentro un checkpoint .pt)."""
        return {
            "mode": self.mode,
            "eps": self.eps,
            "mean": self.feature_mean.tolist(),
            "var": self.feature_var.tolist(),
            "target_mean": self.target_mean.tolist(),
            "target_var": self.target_var.tolist(),
        }

    @classmethod
    def from_dict(cls, stats_dict: dict[str, Any]) -> "ArcsinhScaler":
        """Ricostruisce lo scaler da un dizionario salvato in un checkpoint."""
        return cls(stats_dict=stats_dict)

    def transform_features(self, x: np.ndarray, cols: list[int] | None = None) -> np.ndarray:
        """
        Normalizza le feature (es. shape (T, 21) o (T, 18) se cols=range(18)).
        I valori NaN rimangono NaN senza generare warning.
        """
        x = np.asarray(x, dtype=np.float32)
        mean = self.feature_mean if cols is None else self.feature_mean[cols]
        std = self.feature_std if cols is None else self.feature_std[cols]

        z = (x - mean) / std
        return np.arcsinh(z)

    def inverse_transform_features(self, y: np.ndarray, cols: list[int] | None = None) -> np.ndarray:
        """Inverte la normalizzazione sulle feature."""
        y = np.clip(np.asarray(y, dtype=np.float32), -MAX_ARCSINH_MAGNITUDE, MAX_ARCSINH_MAGNITUDE)
        mean = self.feature_mean if cols is None else self.feature_mean[cols]
        std = self.feature_std if cols is None else self.feature_std[cols]

        return np.sinh(y) * std + mean

    def transform_target(self, target: ArrayOrTensor) -> ArrayOrTensor:
        """
        Normalizza i target (NDVI, GNDVI, EVI) sull'ultima dimensione (..., 3).
        Accetta NumPy array o PyTorch Tensor.
        """
        if isinstance(target, torch.Tensor):
            mean = torch.as_tensor(self.target_mean, dtype=target.dtype, device=target.device)
            std = torch.as_tensor(self.target_std, dtype=target.dtype, device=target.device)
            return torch.arcsinh((target - mean) / std)

        target = np.asarray(target, dtype=np.float32)
        z = (target - self.target_mean) / self.target_std
        return np.arcsinh(z)

    def inverse_transform_target(
        self,
        y: ArrayOrTensor,
        target_axis: int | None = None,
    ) -> ArrayOrTensor:
        """
        Inverte la normalizzazione sui target o sulle predizioni dei quantili.
        Convenzione shape del progetto:
          - Target senza quantili: (3_step, 3_indici) o (Batch, 3_step, 3_indici) -> target_axis = -1
          - Predizioni coi 3 quantili: (Batch, 3_step, 3_indici, 3_quantili)      -> target_axis = -2
        Per un singolo campione 3D coi quantili (3_step, 3_indici, 3_quantili), passare target_axis=-2.
        """
        if not isinstance(y, torch.Tensor):
            y = np.asarray(y, dtype=np.float32)

        if target_axis is None:
            target_axis = -2 if y.ndim == 4 else -1

        if y.shape[target_axis] != 3:
            raise ValueError(
                f"Attesa dimensione 3 su target_axis={target_axis}, trovata shape {tuple(y.shape)}"
            )

        shape = [1] * y.ndim
        shape[target_axis] = 3

        if isinstance(y, torch.Tensor):
            y_safe = torch.clamp(y, -MAX_ARCSINH_MAGNITUDE, MAX_ARCSINH_MAGNITUDE)
            mean = torch.as_tensor(self.target_mean, dtype=y.dtype, device=y.device).view(*shape)
            std = torch.as_tensor(self.target_std, dtype=y.dtype, device=y.device).view(*shape)
            return torch.sinh(y_safe) * std + mean

        y_safe = np.clip(y, -MAX_ARCSINH_MAGNITUDE, MAX_ARCSINH_MAGNITUDE)
        mean = self.target_mean.reshape(*shape)
        std = self.target_std.reshape(*shape)
        return np.sinh(y_safe) * std + mean