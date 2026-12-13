"""Split interno del train ufficiale: aree crop >= 60% e validation temporale (~20%).

- Si tengono solo le finestre delle aree elencate in configs/train_tiles_crop60.txt
  (elenco dei docenti); le altre sono "excluded".
- fit: finestre che terminano (future_end) prima della data di taglio.
- validation: finestre che iniziano (history_start) da val_start_date in poi; tra le due date
  c'e' una settimana di separazione, quindi nessuna finestra di validation si sovrappone al fit.
- Le finestre a cavallo del taglio sono "excluded".
- La validation e' divisa a meta' per finestra in selection (early stopping e scelta degli
  iperparametri) e calibration (calibrazione post-hoc dei quantili). La divisione dipende solo
  da SHA-256 di (seed, area, indice): identica su ogni macchina e indipendente dal seed del modello."""

import hashlib
from dataclasses import dataclass
from datetime import date
from typing import Any, Iterable
import numpy as np
from src import config

# Partizioni di una finestra del train ufficiale.
PARTITIONS = ("fit", "selection", "calibration", "excluded")
# Mappatura tra i due split della famiglia train e le partizioni interne ammesse.
PARTITIONS_BY_SPLIT = {
    "train": frozenset({"fit"}),
    "train_val": frozenset({"selection", "calibration"}),
}

def _to_iso_date(val: Any) -> str:
    """Converte un timestamp in YYYY-MM-DD."""
    # Decodifica eventuali stringhe di byte provenienti da array NumPy/NPZ prima di estrarre i 10 caratteri ISO.
    if isinstance(val, (bytes, np.bytes_)):
        val = val.decode("utf-8")
    return str(val)[:10]


def _as_date(val: Any) -> date:
    # Parsa un timestamp generico in un oggetto datetime.date per confronti cronologici esatti.
    return date.fromisoformat(_to_iso_date(val))


def _uniform(seed: int, salt: str, area_name: str, index: int) -> float:
    """Numero in [0, 1) riproducibile, derivato da SHA-256."""
    # Calcola l'hash SHA-256 della chiave univoca della finestra e normalizza i primi 8 byte in [0, 1).
    digest = hashlib.sha256(f"{seed}:{salt}:{area_name}:{int(index)}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2.0 ** 64


@dataclass(frozen=True)
class SplitPolicy:
    """Una sola configurazione riusabile da Dataset, scaler, manifest e checkpoint.
    I valori omessi vengono letti da src.config al momento della creazione."""

    train_areas: frozenset[str] | None = None
    train_cutoff_date: str | None = None
    val_start_date: str | None = None
    calibration_fraction_of_val: float | None = None
    seed: int | None = None

    def __post_init__(self) -> None:
        # Popola i parametri omessi leggendo i valori correnti da src.config al momento dell'istanziazione.
        for name, default in (("train_areas", config.TRAIN_AREAS),
                              ("train_cutoff_date", config.TRAIN_CUTOFF_DATE),
                              ("val_start_date", config.VAL_START_DATE),
                              ("calibration_fraction_of_val", config.CALIBRATION_FRACTION_OF_VAL),
                              ("seed", config.SPLIT_SEED)):
            if getattr(self, name) is None:
                object.__setattr__(self, name, default)

        # Normalizza i nomi delle aree aggiungendo il suffisso '.npz' se assente e verifica che l'elenco non sia vuoto.
        areas = frozenset(a if a.endswith(".npz") else f"{a}.npz" for a in self.train_areas)
        if not areas:
            raise ValueError("Serve almeno un'area di training.")

        # Valida coerenza cronologica tra cutoff del fit e inizio della validation, e l'intervallo della frazione di calibrazione.
        cutoff, start = _as_date(self.train_cutoff_date), _as_date(self.val_start_date)
        if cutoff > start:
            raise ValueError("Il cutoff del fit non puo' superare l'inizio della validation.")
        if not 0 < self.calibration_fraction_of_val < 1:
            raise ValueError("La frazione di calibration deve essere in (0, 1).")

        # Salva tutti gli attributi in forma canonica tramite object.__setattr__ (necessario perché la dataclass è frozen).
        object.__setattr__(self, "train_areas", areas)
        object.__setattr__(self, "train_cutoff_date", cutoff.isoformat())
        object.__setattr__(self, "val_start_date", start.isoformat())
        object.__setattr__(self, "calibration_fraction_of_val", float(self.calibration_fraction_of_val))
        object.__setattr__(self, "seed", int(self.seed))

    def classify(self, area_name: str, index: int, history_start: Any, future_end: Any) -> str:
        """Partizione della finestra `index` del file `area_name` (es. '29SND.npz')."""
        # Verifica che la data di inizio della history preceda rigorosamente la fine del future.
        h, e = _as_date(history_start), _as_date(future_end)
        if h >= e:
            raise ValueError("Cronologia della finestra non valida.")
        # 1) Le aree fuori dal sottoinsieme autorizzato (crop >= 60%) sono sempre escluse.
        if area_name not in self.train_areas:
            return "excluded"
        # 2) Le finestre che terminano strettamente prima del cutoff appartengono al fit.
        if e < _as_date(self.train_cutoff_date):
            return "fit"
        # 3) Le finestre che iniziano prima di val_start_date sono escluse.
        if h < _as_date(self.val_start_date):
            return "excluded"
        # 4) La validation residua viene divisa deterministicamente tra calibration e selection tramite hash SHA-256.
        if _uniform(self.seed, "calibration", area_name, index) < self.calibration_fraction_of_val:
            return "calibration"
        return "selection"

    def to_dict(self) -> dict:
        # Serializza la policy in formato canonico per salvarla in manifest, scaler e checkpoint.
        return {"scheme": "crop60_temporal_v1",
                "train_areas": sorted(self.train_areas),
                "train_cutoff_date": self.train_cutoff_date,
                "val_start_date": self.val_start_date,
                "calibration_fraction_of_val": self.calibration_fraction_of_val,
                "seed": self.seed}


def classify_train_window(area_name: str, index: int, history_start: Any, future_end: Any, *,
                          train_areas: Iterable[str] | None = None) -> str:
    """Assegna una finestra del train ufficiale a una sola partizione."""
    # Helper di convenienza per classificare una singola finestra senza istanziare manualmente SplitPolicy.
    policy = SplitPolicy() if train_areas is None else SplitPolicy(frozenset(train_areas))
    return policy.classify(area_name, index, history_start, future_end)