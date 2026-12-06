"""Lettura e validazione del formato distribuito dai docenti.

I file NPZ contengono array object: allow_pickle e' necessario. Usare
esclusivamente archivi attendibili. future_noise non viene mai caricato.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.config import (
    COV_COLS, FEATURE_NAMES, HIST_TARGET_COLS, HISTORY_CLEAR_SKY_STEPS,
    FORECAST_CLEAR_SKY_STEPS, TARGET_NAMES, TEMPORAL_COLS,
)
from src.Prep.splitting import SplitPolicy, _to_iso_date


def find_npz_files(folder: Path, *, trusted_root: Path | None = None) -> list[Path]:
    """Accetta un file o una directory con un solo insieme di file NPZ."""
    folder = Path(folder)
    if folder.is_file() and folder.suffix == ".npz":
        paths = [folder]
    elif folder.is_dir():
        paths = sorted(folder.rglob("*.npz"))
        if len({p.parent for p in paths}) > 1:
            raise ValueError(f"Piu' sottocartelle NPZ in {folder}: specificare un solo split.")
    else:
        paths = []
    if not paths:
        raise FileNotFoundError(f"Nessun file NPZ in {folder}")
    resolved = [p.resolve() for p in paths]
    if len(set(resolved)) != len(paths):
        raise ValueError(f"File NPZ duplicati tramite link in {folder}")
    if trusted_root is not None:
        root = trusted_root.resolve()
        if any(not p.is_relative_to(root) for p in resolved):
            raise ValueError("Un file NPZ dello split interno punta fuori dal train ufficiale.")
    return paths


def _mask_for(values: np.ndarray, mask: np.ndarray | None, name: str,
              *, strict: bool = False) -> np.ndarray:
    """True = mancante. Non accetta valori non finiti dichiarati osservati."""
    if mask is None:
        if strict:
            raise ValueError(f"Maschera obbligatoria mancante: {name}")
        return ~np.isfinite(values)
    raw_mask = np.asarray(mask)
    if raw_mask.shape != values.shape or raw_mask.dtype != np.bool_:
        raise ValueError(f"Forma o dtype errato per {name}: {raw_mask.shape}, {raw_mask.dtype}")
    finite = np.isfinite(values)
    if np.any(~raw_mask & ~finite):
        raise ValueError(f"{name}: valore non finito dichiarato osservato.")
    if strict and (np.isinf(values).any() or np.any(raw_mask & finite)):
        raise ValueError(f"{name}: incoerenza tra maschera e valori originali.")
    return raw_mask


def _dates(values: Any, length: int, name: str) -> np.ndarray:
    try:
        d = np.asarray(values, dtype="datetime64[D]")
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Timestamp non interpretabili: {name}") from exc
    if d.shape != (length,) or np.isnat(d).any():
        raise ValueError(f"Timestamp non validi: {name}, shape {d.shape}")
    return d


def checked_arrays(history, future, target, positions, history_mask=None,
                   future_mask=None, target_mask=None, *, strict=False):
    """Controlli comuni sugli array, senza normalizzare o imputare."""
    h = np.asarray(history, dtype=np.float32)
    f = np.asarray(future, dtype=np.float32)
    if h.ndim != 2 or h.shape[1] != len(FEATURE_NAMES) or len(h) == 0:
        raise ValueError(f"Shape history non valida: {h.shape}")
    allowed_future_dims = (len(FEATURE_NAMES),) if strict else (len(FEATURE_NAMES), len(COV_COLS))
    if f.ndim != 2 or f.shape[1] not in allowed_future_dims or len(f) == 0:
        raise ValueError(f"Shape future non valida: {f.shape}")
    hm = _mask_for(h, history_mask, "history_mask", strict=strict)
    fm = _mask_for(f, future_mask, "future_mask", strict=strict)
    # Le tre colonne vegetative future non sono input ammessi.
    if f.shape[1] == len(FEATURE_NAMES) and np.any(~fm[:, HIST_TARGET_COLS]):
        raise ValueError("Indici vegetativi futuri dichiarati osservati.")
    if strict and f.shape[1] == len(FEATURE_NAMES) and np.isfinite(f[:, HIST_TARGET_COLS]).any():
        raise ValueError("Indici vegetativi futuri presenti nel dataset ufficiale.")
    if np.any(hm[:, TEMPORAL_COLS]) or np.any(fm[:, TEMPORAL_COLS]):
        raise ValueError("Calendario mancante: verificare i timestamp e la codifica originale.")
    clear = np.flatnonzero((~hm[:, HIST_TARGET_COLS]).any(axis=1))
    if len(clear) != HISTORY_CLEAR_SKY_STEPS:
        raise ValueError(f"Attese 3 acquisizioni storiche, trovate {len(clear)}.")
    po = np.asarray(positions)
    if (po.shape != (FORECAST_CLEAR_SKY_STEPS,) or not np.issubdtype(po.dtype, np.integer)
            or np.any(po < 0) or np.any(po >= len(f))):
        raise ValueError(f"Posizioni target non valide: {po}")
    po = po.astype(np.int64, copy=False)
    if np.any(np.diff(po) <= 0) or po[-1] != len(f) - 1:
        raise ValueError(f"Posizioni target non crescenti o fine future incoerente: {po}")
    has_target = target is not None
    if not has_target:
        if strict:
            raise ValueError("Target assenti in uno split ufficiale.")
        t = np.full((FORECAST_CLEAR_SKY_STEPS, len(TARGET_NAMES)), np.nan, np.float32)
        tm = np.ones(t.shape, dtype=bool)
    else:
        t = np.asarray(target, dtype=np.float32)
        if t.shape != (FORECAST_CLEAR_SKY_STEPS, len(TARGET_NAMES)):
            raise ValueError(f"Shape target non valida: {t.shape}")
        tm = _mask_for(t, target_mask, "target_mask", strict=strict)
    return h, f, t, hm, fm, tm, po, clear, has_target


@dataclass
class RawWindow:
    history: np.ndarray
    future: np.ndarray
    target: np.ndarray
    history_mask: np.ndarray
    future_mask: np.ndarray
    target_mask: np.ndarray
    positions: np.ndarray
    history_dates: np.ndarray
    future_dates: np.ndarray
    target_dates: np.ndarray
    climate: str
    area: str
    sample_id: str
    source_csv: str | None
    has_target: bool

    @property
    def semantic_key(self) -> tuple | None:
        if self.source_csv is None:
            return None
        return (self.area, self.source_csv, str(self.history_dates[0]),
                str(self.history_dates[-1]), tuple(map(str, self.target_dates)))


class RawArea:
    """Carica un solo NPZ; i metadati JSON sono obbligatori negli split ufficiali."""

    def __init__(self, path: Path, root: Path, *, strict: bool = True):
        self.path, self.root, self.strict = Path(path), Path(root), strict
        self.area = self.path.stem
        required = {"history", "future", "history_timestamps", "future_timestamps",
                    "future_target_positions"}
        optional = {"history_mask", "future_mask", "target", "target_mask",
                    "target_timestamps", "climate"}
        if strict:
            required |= optional
        # Si accede solo ai campi necessari, mai a future_noise.
        with np.load(self.path, allow_pickle=True) as z:
            missing = required - set(z.files)
            if missing:
                raise ValueError(f"{self.path}: campi mancanti {sorted(missing)}")
            self.arrays = {k: z[k] for k in sorted(required | (optional & set(z.files)))}
        self.n = len(self.arrays["history"])
        if any(len(v) != self.n for v in self.arrays.values()):
            raise ValueError(f"{self.path}: numerosita' degli array incoerenti.")
        meta_path = self.path.with_suffix(".json")
        self.records = None
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("feature_names") != FEATURE_NAMES or meta.get("target_names") != TARGET_NAMES:
                raise ValueError(f"{meta_path}: ordine delle feature o dei target non conforme.")
            if str(meta.get("area")) != self.area:
                raise ValueError(f"{meta_path}: area incoerente con il nome del file.")
            self.records = meta.get("metadata_records")
            if not isinstance(self.records, list) or len(self.records) != self.n:
                raise ValueError(f"{meta_path}: metadata_records incoerente.")
        elif strict:
            raise FileNotFoundError(f"Metadati mancanti: {meta_path}")

    def __len__(self):
        return self.n

    def _value(self, name, i):
        return self.arrays[name][i] if name in self.arrays else None

    def position_id(self, i: int) -> str:
        rel = self.path.name if self.root.is_file() else self.path.relative_to(self.root).as_posix()
        return f"{rel}:{i}"

    def partition(self, i: int, policy: SplitPolicy) -> str:
        return policy.classify(self.path.name, i, self.arrays["history_timestamps"][i][0],
                               max(_to_iso_date(self.arrays["target_timestamps"][i][-1]),
                                   _to_iso_date(self.arrays["future_timestamps"][i][-1])))

    def window(self, i: int) -> RawWindow:
        try:
            return self._window(i)
        except (ValueError, TypeError, IndexError, KeyError) as exc:
            raise ValueError(f"{self.path.name}:{i}: {exc}") from exc

    def _window(self, i: int) -> RawWindow:
        h, f, t, hm, fm, tm, po, _, has_target = checked_arrays(
            self._value("history", i), self._value("future", i), self._value("target", i),
            self._value("future_target_positions", i), self._value("history_mask", i),
            self._value("future_mask", i), self._value("target_mask", i), strict=self.strict)
        hd = _dates(self._value("history_timestamps", i), len(h), "history")
        fd = _dates(self._value("future_timestamps", i), len(f), "future")
        td_value = self._value("target_timestamps", i)
        td = fd[po] if td_value is None else _dates(td_value, len(po), "target")
        day = np.timedelta64(1, "D")
        if np.any(np.diff(hd) != day) or np.any(np.diff(fd) != day) or fd[0] - hd[-1] != day:
            raise ValueError("Timeline giornaliera non consecutiva.")
        if not np.array_equal(fd[po], td) or fd[-1] != td[-1]:
            raise ValueError("Posizioni target, timestamp o fine della finestra incoerenti.")
        climate_value = self._value("climate", i)
        climate = (str(climate_value) if climate_value is not None else "unknown")
        if isinstance(climate_value, (bytes, np.bytes_)):
            climate = climate_value.decode("utf-8")
        csv = None
        if self.records is not None:
            r = self.records[i]
            csv = r.get("csv")
            if not isinstance(csv, str) or not csv:
                raise ValueError("CSV di origine non identificato.")
            for k, expected in (("history_start", hd[0]), ("history_end", hd[-1]),
                                ("future_start", td[0]), ("future_end", td[-1])):
                if _to_iso_date(r.get(k)) != str(expected):
                    raise ValueError(f"Data metadata_records incoerente: {k}")
            if str(r.get("area")) != self.area or str(r.get("climate")) != climate:
                raise ValueError("Area o clima nei metadati incoerente.")
        prefix = self.root.parent.name if self.root.is_file() else self.root.name
        return RawWindow(h, f, t, hm, fm, tm, po, hd, fd, td, climate, self.area,
                         f"{prefix}/{self.position_id(i)}", csv, has_target)
