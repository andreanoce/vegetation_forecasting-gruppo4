"""Regole comuni per fit, validation spaziale e validation temporale."""

from dataclasses import dataclass
from datetime import date
from typing import Any, Iterable

import numpy as np

from src.config import SPATIAL_VAL_AREAS, TRAIN_CUTOFF_DATE, VAL_START_DATE

PARTITIONS_BY_SPLIT = {
    "train": frozenset({"fit"}),
    "train_val_s": frozenset({"val_s"}),
    "train_val_t": frozenset({"val_t"}),
    "train_val": frozenset({"val_s", "val_t"}),
}


def _to_iso_date(val: Any) -> str:
    """Converte un timestamp in YYYY-MM-DD."""
    if isinstance(val, (bytes, np.bytes_)):
        val = val.decode("utf-8")
    return str(val)[:10]


def _as_date(val: Any) -> date:
    return date.fromisoformat(_to_iso_date(val))


@dataclass(frozen=True)
class SplitPolicy:
    """Una sola configurazione riusabile dal Dataset e dallo scaler."""

    train_cutoff_date: str = TRAIN_CUTOFF_DATE
    val_start_date: str = VAL_START_DATE
    spatial_val_areas: frozenset[str] = frozenset(SPATIAL_VAL_AREAS)

    def __post_init__(self) -> None:
        cutoff = _as_date(self.train_cutoff_date)
        start = _as_date(self.val_start_date)
        if cutoff > start:
            raise ValueError("Il cutoff del fit non puo' superare l'inizio della validation.")
        object.__setattr__(self, "train_cutoff_date", cutoff.isoformat())
        object.__setattr__(self, "val_start_date", start.isoformat())
        object.__setattr__(self, "spatial_val_areas", frozenset(self.spatial_val_areas))

    def classify(self, area_name: str, history_start: Any, target_end: Any,
                 future_end: Any | None = None) -> str:
        h = _as_date(history_start)
        t = _as_date(target_end)
        f = _as_date(future_end) if future_end is not None else t
        if h >= t or f < t:
            raise ValueError("Cronologia della finestra non valida.")
        if area_name in self.spatial_val_areas:
            return "val_s"
        if max(t, f) < _as_date(self.train_cutoff_date):
            return "fit"
        if h >= _as_date(self.val_start_date):
            return "val_t"
        return "excluded"

    def to_dict(self) -> dict:
        return {"train_cutoff_date": self.train_cutoff_date,
                "val_start_date": self.val_start_date,
                "spatial_val_areas": sorted(self.spatial_val_areas)}


def classify_train_window(
    area_name: str, history_start: Any, target_end: Any,
    train_cutoff_date: str = TRAIN_CUTOFF_DATE,
    val_start_date: str = VAL_START_DATE,
    spatial_val_areas: Iterable[str] | None = None,
    *, future_end: Any | None = None,
) -> str:
    """Assegna una finestra del train ufficiale a una sola partizione."""
    policy = SplitPolicy(train_cutoff_date, val_start_date,
                         frozenset(SPATIAL_VAL_AREAS if spatial_val_areas is None else spatial_val_areas))
    return policy.classify(area_name, history_start, target_end, future_end)
