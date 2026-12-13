"""Scaler arcsinh comune, con provenienza e stima sulle sole finestre di fit."""

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Union
import numpy as np
import torch
from src import config
from src.preprocessing.raw_data import RawArea, find_npz_files
from src.preprocessing.splitting import SplitPolicy

ArrayOrTensor = Union[np.ndarray, torch.Tensor]
_MODE = "standardization_arcsinh"

class _Moments:
    """Momenti incrementali in float64."""

    def __init__(self, n_columns: int):
        # Contatore osservazioni valide, media corrente e somma degli scarti quadratici per colonna.
        self.count = np.zeros(n_columns, dtype=np.int64)
        self.mean = np.zeros(n_columns, dtype=np.float64)
        self.m2 = np.zeros(n_columns, dtype=np.float64)

    def update(self, x: np.ndarray) -> None:
        # Aggiorna media e M2 per blocchi ignorando NaN e Inf.
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != len(self.mean):
            raise ValueError(f"Shape non valida per i momenti: {x.shape}")
        valid = np.isfinite(x)
        n = valid.sum(axis=0)
        # Calcola media e somma degli scarti quadratici del blocco corrente.
        sums = np.where(valid, x, 0.0).sum(axis=0)
        mu = np.divide(sums, n, out=np.zeros_like(sums), where=n > 0)
        m2 = np.square(np.where(valid, x - mu, 0.0)).sum(axis=0)
        # Combina i momenti del blocco con quelli accumulati in modo numericamente stabile.
        total = self.count + n
        delta = mu - self.mean
        ratio = np.divide(n, total, out=np.zeros_like(mu), where=total > 0)
        self.m2 += m2 + delta**2 * self.count * ratio
        self.mean += delta * ratio
        self.count = total

    def finalize(self) -> tuple[np.ndarray, np.ndarray]:
        # Restituisce media e varianza di popolazione, bloccando colonne mai osservate.
        if np.any(self.count == 0):
            raise ValueError(f"Colonne senza osservazioni nel fit: {np.flatnonzero(self.count == 0)}")
        return self.mean.copy(), self.m2 / self.count


def _official_match(data: dict[str, Any]) -> bool:
    # Verifica la corrispondenza esatta tra un dizionario scaler e le statistiche ufficiali in config.py.
    ref = config.OFFICIAL_TRAIN_SCALER_STATS
    try:
        return (data.get("mode", _MODE) == ref["mode"]
                and float(data.get("eps", 1e-5)) == ref["eps"]
                and all(np.array_equal(np.asarray(data[k], np.float64), np.asarray(ref[k], np.float64))
                        for k in ("mean", "var", "target_mean", "target_var")))
    except (KeyError, TypeError, ValueError):
        return False


class ArcsinhScaler:
    """Normalizzazione arcsinh e inversa, con statistiche feature/target separate.
    Per compatibilita', ArcsinhScaler() carica lo scaler ufficiale. La pipeline
    sperimentale usa esplicitamente fit_on_train() e riutilizza la stessa
    istanza per tutte le partizioni. Per inferenza caricare le statistiche
    effettive del checkpoint, non ricalcolarle."""

    def __init__(self, scaler_path: Union[str, Path, None] = None,
                 stats_dict: dict[str, Any] | None = None):
        # 1) Carica i parametri da stats_dict, da file JSON, dallo scaler.json del train o dal fallback integrato.
        if scaler_path is not None and stats_dict is not None:
            raise ValueError("Specificare scaler_path oppure stats_dict, non entrambi.")
        if stats_dict is not None:
            data = copy.deepcopy(stats_dict)
        elif scaler_path is not None:
            data = json.loads(Path(scaler_path).expanduser().read_text(encoding="utf-8"))
        elif config.TRAIN_SCALER_PATH.is_file():
            data = json.loads(config.TRAIN_SCALER_PATH.read_text(encoding="utf-8"))
            if not _official_match(data):
                raise ValueError("Lo scaler.json del train non coincide con le statistiche ufficiali integrate.")
        else:
            data = copy.deepcopy(config.OFFICIAL_TRAIN_SCALER_STATS)

        # 2) Valida modalità, epsilon e vettori di media/varianza per feature (21) e target (3).
        self.mode = data.get("mode", _MODE)
        self.eps = float(data.get("eps", 1e-5))
        if self.mode != _MODE or not np.isfinite(self.eps) or self.eps <= 0:
            raise ValueError("Modalita' o epsilon dello scaler non validi.")
        self.feature_mean = self._vector(data, "mean", len(config.FEATURE_NAMES))
        self.feature_var = self._vector(data, "var", len(config.FEATURE_NAMES), variance=True)
        self.target_mean = self._vector(data, "target_mean", len(config.TARGET_NAMES))
        self.target_var = self._vector(data, "target_var", len(config.TARGET_NAMES), variance=True)
        # Calcola le deviazioni standard stabilizzate con epsilon.
        self.feature_std = np.sqrt(self.feature_var + self.eps)
        self.target_std = np.sqrt(self.target_var + self.eps)
        if not (np.isfinite(self.feature_std).all() and np.isfinite(self.target_std).all()):
            raise ValueError("Deviazioni standard non finite.")

        # 3) Registra e valida i metadati di provenienza (official, fit_only oppure external).
        self.source = data.get("source", "official" if _official_match(data) else "external")
        self.provenance = copy.deepcopy(data.get("provenance", {}))
        if not isinstance(self.provenance, dict) or self.source not in {"official", "fit_only", "external"}:
            raise ValueError("Provenienza dello scaler non valida.")
        if self.source == "official" and not _official_match(data):
            raise ValueError("Statistiche dichiarate ufficiali ma differenti da quelle distribuite.")
        # Per gli scaler fit_only esige split_policy, numero finestre di fit e hash SHA-256 completo.
        if self.source == "fit_only":
            if (not isinstance(self.provenance.get("split_policy"), dict)
                    or not isinstance(self.provenance.get("fit_windows"), int)
                    or self.provenance["fit_windows"] <= 0
                    or not isinstance(self.provenance.get("fit_id_sha256"), str)
                    or len(self.provenance["fit_id_sha256"]) != 64):
                raise ValueError("Provenienza fit-only incompleta.")

    @staticmethod
    def _vector(data: dict, key: str, length: int, *, variance: bool = False) -> np.ndarray:
        # Converte un elenco JSON in array float64 immutabile verificando lunghezza, finitezza e non-negatività per le varianze.
        a = np.array(data[key], dtype=np.float64, copy=True)
        if a.shape != (length,) or not np.isfinite(a).all() or (variance and np.any(a < 0)):
            raise ValueError(f"Statistiche non valide: {key}, shape={a.shape}")
        a.setflags(write=False)
        return a

    @classmethod
    def fit_on_train(cls, policy: SplitPolicy | None = None) -> "ArcsinhScaler":
        """Stima solo su fit, mai su validation o split esterni.
        Feature: righe giornaliere di history e covariate future perturbate,
        prima dell'imputazione; target: solo valori validi. Le finestre sono
        pesate per osservazione, quindi i giorni ripetuti in finestre
        sovrapposte sono conteggiati piu' volte."""
        policy = policy or SplitPolicy()
        root = config.resolve_dataset_folder("train")
        fm, tm = _Moments(len(config.FEATURE_NAMES)), _Moments(len(config.TARGET_NAMES))
        fingerprint = hashlib.sha256()
        n_fit = 0
        seen_areas = set()
        seen_keys = set()

        # Scorre le aree del train ufficiale una alla volta per contenere il picco di memoria.
        for path in find_npz_files(root, trusted_root=root):
            seen_areas.add(path.name)
            if path.name not in policy.train_areas:
                continue
            area = RawArea(path, root, strict=True, trusted_pickle=True)
            h_rows, f_rows, targets = [], [], []
            for i in range(len(area)):
                # Include esclusivamente le finestre assegnate alla partizione fit dalla SplitPolicy.
                if area.partition(i, policy) != "fit":
                    continue
                w = area.window(i)
                # Verifica l'unicità semantica delle finestre all'interno del fit.
                if w.semantic_key is not None:
                    if w.semantic_key in seen_keys:
                        raise ValueError(f"Finestra semantica duplicata nel fit: {w.sample_id}")
                    seen_keys.add(w.semantic_key)
                # Sostituisce i valori mascherati con NaN così che _Moments li escluda dalla stima.
                h_rows.append(np.where(w.history_mask, np.nan, w.history))
                # Solo le covariate future ammesse; gli indici futuri non contribuiscono.
                f = np.full((len(w.future), len(config.FEATURE_NAMES)), np.nan, dtype=np.float32)
                f[:, config.COV_COLS] = np.where(w.future_mask[:, config.COV_COLS], np.nan,
                                                 w.future[:, config.COV_COLS])
                f_rows.append(f)
                targets.append(np.where(w.target_mask, np.nan, w.target))
                # Aggiorna l'impronta SHA-256 degli ID delle finestre usate per il fit dello scaler.
                fingerprint.update(f"{area.position_id(i)}:fit\n".encode("utf-8"))
                n_fit += 1
            # Aggiorna i momenti incrementali a livello di singola area.
            if h_rows:
                fm.update(np.concatenate(h_rows, axis=0))
                fm.update(np.concatenate(f_rows, axis=0))
                tm.update(np.concatenate(targets, axis=0))

        # Controlla che tutte le aree richieste dalla policy crop60 siano state effettivamente trovate.
        if missing := policy.train_areas - seen_areas:
            raise ValueError(f"Aree di training mancanti nel train ufficiale: {sorted(missing)}")
        feature_mean, feature_var = fm.finalize()
        target_mean, target_var = tm.finalize()
        # Costruisce lo scaler fit_only corredato di metadati completi di provenienza.
        return cls(stats_dict={
            "mode": _MODE, "eps": config.OFFICIAL_TRAIN_SCALER_STATS["eps"],
            "mean": feature_mean.tolist(), "var": feature_var.tolist(),
            "target_mean": target_mean.tolist(), "target_var": target_var.tolist(),
            "source": "fit_only",
            "provenance": {"split_policy": policy.to_dict(), "fit_windows": n_fit,
                           "fit_id_sha256": fingerprint.hexdigest(),
                           "feature_counts": fm.count.tolist(), "target_counts": tm.count.tolist(),
                           "weighting": "window_rows_ddof0"},
        })

    def validate_for_policy(self, policy: SplitPolicy) -> None:
        """Protezione contro scaler esterni o fit-only di un'altra partizione."""
        # Blocca scaler senza provenienza verificata o stimati con una SplitPolicy differente.
        if self.source == "external":
            raise ValueError("Per gli split interni usare scaler official o fit_only con provenienza.")
        if self.source == "fit_only" and self.provenance["split_policy"] != policy.to_dict():
            raise ValueError("Lo scaler fit-only appartiene a un altro protocollo di splitting.")

    def to_dict(self) -> dict[str, Any]:
        # Serializza statistiche e provenienza in un dizionario pronto per JSON o checkpoint.
        return {"mode": self.mode, "eps": self.eps, "mean": self.feature_mean.tolist(),
                "var": self.feature_var.tolist(), "target_mean": self.target_mean.tolist(),
                "target_var": self.target_var.tolist(), "source": self.source,
                "provenance": copy.deepcopy(self.provenance)}

    @classmethod
    def from_dict(cls, stats_dict: dict[str, Any]) -> "ArcsinhScaler":
        # Costruisce uno scaler a partire da un dizionario in memoria.
        return cls(stats_dict=stats_dict)

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "ArcsinhScaler":
        # Costruisce uno scaler leggendo un file JSON su disco.
        return cls(scaler_path=path)

    def to_json(self, path: Union[str, Path], *, overwrite: bool = False) -> Path:
        # Salva lo scaler in JSON vietando di scrivere dentro DATA_DIR e, di default, impedendo sovrascritture.
        p = Path(path).expanduser().resolve()
        if p.is_relative_to(config.DATA_DIR.resolve()):
            raise ValueError("Non salvare scaler sperimentali dentro i dati originali.")
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w" if overwrite else "x", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, allow_nan=False)
            f.write("\n")
        return p

    @staticmethod
    def _numpy_transform(x, mean, std, *, inverse=False) -> np.ndarray:
        # Applica arcsinh((x - mean) / std) oppure l'inversa sinh(x) * std + mean in float64 e restituisce float32.
        x = np.asarray(x, dtype=np.float64)
        if np.isinf(x).any():
            raise ValueError("Valori infiniti in ingresso allo scaler.")
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            z = (np.sinh(x) * std + mean if inverse else np.arcsinh((x - mean) / std)).astype(np.float32)
        # I NaN in ingresso vengono preservati, mentre un valore finito che trabocca in Inf/NaN solleva OverflowError.
        if np.any(np.isfinite(x) & ~np.isfinite(z)):
            raise OverflowError("Trasformazione non finita: controllare valori e scala, nessun clipping automatico.")
        return z

    def _feature_stats(self, x, cols):
        # Seleziona media e deviazione standard delle feature richieste (tutte o sottoinsieme `cols`) e valida l'ultimo asse.
        mean = self.feature_mean if cols is None else self.feature_mean[cols]
        std = self.feature_std if cols is None else self.feature_std[cols]
        if np.ndim(x) == 0 or np.shape(x)[-1] != len(mean):
            raise ValueError(f"Attese {len(mean)} feature sull'ultimo asse, trovata shape {np.shape(x)}")
        return mean, std

    def transform_features(self, x: np.ndarray, cols: list[int] | None = None) -> np.ndarray:
        # Normalizza un array NumPy di feature nello spazio arcsinh.
        return self._numpy_transform(x, *self._feature_stats(x, cols))

    def inverse_transform_features(self, y: np.ndarray, cols: list[int] | None = None) -> np.ndarray:
        # Riporta un array NumPy di feature dallo spazio arcsinh alla scala fisica originale.
        return self._numpy_transform(y, *self._feature_stats(y, cols), inverse=True)

    def _target_transform(self, x: ArrayOrTensor, axis: int, *, inverse=False) -> ArrayOrTensor:
        # Applica la trasformazione diretta o inversa sui 3 indici target lungo l'asse `axis`.
        if not isinstance(x, torch.Tensor):
            x = np.asarray(x)
        if not -x.ndim <= axis < x.ndim or x.shape[axis] != len(config.TARGET_NAMES):
            raise ValueError(f"Asse target {axis} non valido per shape {tuple(x.shape)}")
        # Prepara una shape di broadcasting con 3 sull'asse dei target e 1 su tutti gli altri assi.
        shape = [1] * x.ndim
        shape[axis] = len(config.TARGET_NAMES)
        if isinstance(x, torch.Tensor):
            if not x.is_floating_point():
                raise TypeError("Lo scaler PyTorch richiede un tensore floating point.")
            if torch.isinf(x).any():
                raise ValueError("Valori infiniti in ingresso allo scaler.")
            mean = torch.tensor(self.target_mean, dtype=x.dtype, device=x.device).reshape(shape)
            std = torch.tensor(self.target_std, dtype=x.dtype, device=x.device).reshape(shape)
            y = torch.sinh(x) * std + mean if inverse else torch.asinh((x - mean) / std)
            # Blocca eventuali overflow di sinh su predizioni fuori scala senza applicare clipping silenzioso.
            if (torch.isfinite(x) & ~torch.isfinite(y)).any():
                raise OverflowError("Trasformazione PyTorch non finita, nessun clipping automatico.")
            return y
        return self._numpy_transform(x, self.target_mean.reshape(shape), self.target_std.reshape(shape), inverse=inverse)

    def transform_target(self, target: ArrayOrTensor, target_axis: int = -1) -> ArrayOrTensor:
        # Normalizza i target.
        return self._target_transform(target, target_axis)

    def inverse_transform_target(self, y: ArrayOrTensor, target_axis: int | None = None) -> ArrayOrTensor:
        """Asse indici esplicito da 3 dimensioni in su: -1 per target, -2 per quantili."""
        # Su tensori/array >= 3D impone di specificare esplicitamente l'asse target per evitare scambi tra indici e quantili.
        ndim = y.ndim if isinstance(y, torch.Tensor) else np.ndim(y)
        if target_axis is None:
            if ndim >= 3:
                raise ValueError("Specificare target_axis=-1 (target) oppure -2 (quantili).")
            target_axis = -1
        return self._target_transform(y, target_axis, inverse=True)