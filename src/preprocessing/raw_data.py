"""Lettura e validazione del formato distribuito dai docenti."""

import json
from zipfile import is_zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import numpy as np
from src.config import (
    COV_COLS, FEATURE_NAMES, HIST_TARGET_COLS, HISTORY_CLEAR_SKY_STEPS,
    FORECAST_CLEAR_SKY_STEPS, TARGET_NAMES, TEMPORAL_COLS,
)
from src.preprocessing.splitting import SplitPolicy, _to_iso_date

def find_npz_files(folder: Path, *, trusted_root: Path | None = None) -> list[Path]:
    """Accetta un file o una directory con un solo insieme di file NPZ."""
    folder = Path(folder)
    # Supporta sia un singolo file .npz sia una directory contenente gli .npz di uno split.
    if folder.is_file() and folder.suffix == ".npz":
        paths = [folder]
    elif folder.is_dir():
        paths = sorted(folder.rglob("*.npz"))
        # Impedisce di mescolare file provenienti da più sottocartelle.
        if len({p.parent for p in paths}) > 1:
            raise ValueError(f"Piu' sottocartelle NPZ in {folder}: specificare un solo split.")
    else:
        paths = []
    if not paths:
        raise FileNotFoundError(f"Nessun file NPZ in {folder}")
    # Risolve tutti i percorsi per intercettare link simbolici duplicati o fuori dalla radice fidata.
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
    # Se la maschera è assente, in modalità non strict la ricava dai NaN/Inf dei valori.
    if mask is None:
        if strict:
            raise ValueError(f"Maschera obbligatoria mancante: {name}")
        return ~np.isfinite(values)
    # Verifica corrispondenza esatta di forma e tipo booleano della maschera.
    raw_mask = np.asarray(mask)
    if raw_mask.shape != values.shape or raw_mask.dtype != np.bool_:
        raise ValueError(f"Forma o dtype errato per {name}: {raw_mask.shape}, {raw_mask.dtype}")
    finite = np.isfinite(values)
    # Blocca qualsiasi valore NaN o Inf marcato come osservato (False nella maschera).
    if np.any(~raw_mask & ~finite):
        raise ValueError(f"{name}: valore non finito dichiarato osservato.")
    # In modalità strict vieta anche +/-Inf e valori finiti nascosti sotto maschera True.
    if strict and (np.isinf(values).any() or np.any(raw_mask & finite)):
        raise ValueError(f"{name}: incoerenza tra maschera e valori originali.")
    return raw_mask


def _dates(values: Any, length: int, name: str) -> np.ndarray:
    # Converte una sequenza di timestamp in date giornaliere numpy (datetime64[D]) e verifica lunghezza e assenza di NaT.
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
    # 1) Controlla le dimensioni di history (Th x 21) e future (Tf x 21, oppure Tf x 18 se non strict).
    h = np.asarray(history, dtype=np.float32)
    f = np.asarray(future, dtype=np.float32)
    if h.ndim != 2 or h.shape[1] != len(FEATURE_NAMES) or len(h) == 0:
        raise ValueError(f"Shape history non valida: {h.shape}")
    allowed_future_dims = (len(FEATURE_NAMES),) if strict else (len(FEATURE_NAMES), len(COV_COLS))
    if f.ndim != 2 or f.shape[1] not in allowed_future_dims or len(f) == 0:
        raise ValueError(f"Shape future non valida: {f.shape}")

    # 2) Valida le maschere di history e future secondo la convenzione True = mancante.
    hm = _mask_for(h, history_mask, "history_mask", strict=strict)
    fm = _mask_for(f, future_mask, "future_mask", strict=strict)
    # Le tre colonne vegetative future non sono input ammessi.
    if f.shape[1] == len(FEATURE_NAMES) and np.any(~fm[:, HIST_TARGET_COLS]):
        raise ValueError("Indici vegetativi futuri dichiarati osservati.")
    if strict and f.shape[1] == len(FEATURE_NAMES) and np.isfinite(f[:, HIST_TARGET_COLS]).any():
        raise ValueError("Indici vegetativi futuri presenti nel dataset ufficiale.")
    # Le colonne temporali (day_of_year e armoniche Fourier) devono essere sempre osservate.
    if np.any(hm[:, TEMPORAL_COLS]) or np.any(fm[:, TEMPORAL_COLS]):
        raise ValueError("Calendario mancante: verificare i timestamp e la codifica originale.")

    # 3) Individua i giorni storici clear-sky (almeno una VI osservata) e ne verifica il numero esatto.
    clear = np.flatnonzero((~hm[:, HIST_TARGET_COLS]).any(axis=1))
    if len(clear) != HISTORY_CLEAR_SKY_STEPS:
        raise ValueError(f"Attese 3 acquisizioni storiche, trovate {len(clear)}.")

    # 4) Valida gli indici dei 3 giorni target nel futuro: interi validi, strettamente crescenti e allineati a fine future.
    po = np.asarray(positions)
    if (po.shape != (FORECAST_CLEAR_SKY_STEPS,) or not np.issubdtype(po.dtype, np.integer)
            or np.any(po < 0) or np.any(po >= len(f))):
        raise ValueError(f"Posizioni target non valide: {po}")
    po = po.astype(np.int64, copy=False)
    if np.any(np.diff(po) <= 0) or po[-1] != len(f) - 1:
        raise ValueError(f"Posizioni target non crescenti o fine future incoerente: {po}")

    # 5) Gestisce i target: in inferenza senza etichette crea placeholder NaN completamente mascherati.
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
    # Contenitore tipizzato di una singola finestra validata, prima della normalizzazione.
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
        # Chiave semantica univoca della finestra usata per rilevare duplicati, None se manca il nome CSV.
        if self.source_csv is None:
            return None
        return (self.area, self.source_csv, str(self.history_dates[0]),
                str(self.history_dates[-1]), tuple(map(str, self.target_dates)))


def checked_source_file(path: Path, root: Path) -> Path:
    """Risolve il file prima della lettura e verifica che resti nella sorgente."""
    # Previene path traversal o symlink che puntano a file esterni alla cartella autorizzata.
    resolved = path.resolve(strict=True)
    boundary = root.resolve(strict=True)
    if not resolved.is_file() or not resolved.is_relative_to(boundary):
        raise ValueError(f"File fuori dalla sorgente autorizzata: {path}")
    return resolved


def read_area_metadata(path: Path):
    """Legge il JSON associato; il sidecar rimane nella directory dell'NPZ."""
    # Controlla che il sidecar JSON sia nella stessa cartella e ne verifica schema feature/target e nome area.
    meta_path = checked_source_file(path.with_suffix(".json"), path.parent)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("feature_names") != FEATURE_NAMES or meta.get("target_names") != TARGET_NAMES:
        raise ValueError(f"{meta_path}: ordine delle feature o dei target non conforme.")
    if str(meta.get("area")) != path.stem:
        raise ValueError(f"{meta_path}: area incoerente con il nome del file.")
    records = meta.get("metadata_records")
    if not isinstance(records, list):
        raise ValueError(f"{meta_path}: metadata_records incoerente.")
    return records


class RawArea:
    """Materializza gli array di un NPZ prima di selezionare le finestre."""

    def __init__(self, path: Path, root: Path, *, strict: bool = True,
                 inference_only: bool = False, trusted_pickle: bool = False):
        self.path, self.root, self.strict = Path(path), Path(root), strict
        if strict and inference_only:
            raise ValueError("Il formato supervisionato richiede i target.")
        self.area = self.path.stem
        # Verifica che il file NPZ risieda effettivamente dentro `root`.
        source = checked_source_file(self.path, self.root)

        # Carica il sidecar JSON se presente, se è un symlink o se la modalità è strict.
        meta_path = self.path.with_suffix(".json")
        self.records = None
        if meta_path.exists() or meta_path.is_symlink() or strict:
            self.records = read_area_metadata(self.path)

        # Definisce i campi NPZ obbligatori e opzionali; in modalità inference_only esclude sempre i campi target.
        required = {"history", "future", "history_timestamps", "future_timestamps",
                    "future_target_positions"}
        optional = {"history_mask", "future_mask", "climate"}
        if not inference_only:
            optional |= {"target", "target_mask", "target_timestamps"}
        if strict:
            required |= optional

        # Apre il file verificando che sia un archivio ZIP valido (NPZ) senza nomi di chiavi duplicati.
        with source.open("rb") as stream:
            if not is_zipfile(stream):
                raise ValueError(f"{self.path}: richiesto un archivio NPZ.")
            stream.seek(0)
            with np.load(stream, allow_pickle=trusted_pickle is True) as z:
                if len(z.files) != len(set(z.files)):
                    raise ValueError(f"{self.path}: campi NPZ duplicati.")
                missing = required - set(z.files)
                if missing:
                    raise ValueError(f"{self.path}: campi mancanti {sorted(missing)}")
                # Legge solo le chiavi autorizzate.
                self.arrays = {}
                for key in sorted(required | (optional & set(z.files))):
                    try:
                        self.arrays[key] = z[key]
                    except ValueError as exc:
                        if not trusted_pickle and "Object arrays cannot be loaded" in str(exc):
                            raise ValueError(f"{self.path}: campo {key} object, serve una sorgente NPZ fidata.") from exc
                        raise

        # Verifica che tutti gli array caricati e gli eventuali record JSON abbiano la stessa lunghezza `n`.
        self.n = len(self.arrays["history"])
        if any(len(v) != self.n for v in self.arrays.values()):
            raise ValueError(f"{self.path}: numerosita' degli array incoerenti.")
        if self.records is not None and len(self.records) != self.n:
            raise ValueError(f"{meta_path}: metadata_records incoerente.")

    def __len__(self):
        return self.n

    def _value(self, name, i):
        # Restituisce l'elemento i-esimo dell'array richiesto, oppure None se il campo opzionale non era presente.
        return self.arrays[name][i] if name in self.arrays else None

    def position_id(self, i: int) -> str:
        # Costruisce l'identificativo posizionale relativo della finestra.
        rel = self.path.name if self.root.is_file() else self.path.relative_to(self.root).as_posix()
        return f"{rel}:{i}"

    def partition(self, i: int, policy: SplitPolicy) -> str:
        # Classifica la finestra i-esima nella partizione temporale (fit/selection/calibration/excluded) tramite SplitPolicy.
        return policy.classify(self.path.name, i, self.arrays["history_timestamps"][i][0],
                               max(_to_iso_date(self.arrays["target_timestamps"][i][-1]),
                                   _to_iso_date(self.arrays["future_timestamps"][i][-1])))

    def window(self, i: int) -> RawWindow:
        # Estrae e valida la finestra i-esima, arricchendo eventuali errori con nome file e indice.
        try:
            return self._window(i)
        except (ValueError, TypeError, IndexError, KeyError) as exc:
            raise ValueError(f"{self.path.name}:{i}: {exc}") from exc

    def _window(self, i: int) -> RawWindow:
        # 1) Valida gli array numerici e le maschere della finestra.
        h, f, t, hm, fm, tm, po, _, has_target = checked_arrays(
            self._value("history", i), self._value("future", i), self._value("target", i),
            self._value("future_target_positions", i), self._value("history_mask", i),
            self._value("future_mask", i), self._value("target_mask", i), strict=self.strict)

        # 2) Converte e verifica la continuità giornaliera di history_timestamps, future_timestamps e target_timestamps.
        hd = _dates(self._value("history_timestamps", i), len(h), "history")
        fd = _dates(self._value("future_timestamps", i), len(f), "future")
        td_value = self._value("target_timestamps", i)
        td = fd[po] if td_value is None else _dates(td_value, len(po), "target")
        day = np.timedelta64(1, "D")
        if np.any(np.diff(hd) != day) or np.any(np.diff(fd) != day) or fd[0] - hd[-1] != day:
            raise ValueError("Timeline giornaliera non consecutiva.")
        if not np.array_equal(fd[po], td) or fd[-1] != td[-1]:
            raise ValueError("Posizioni target, timestamp o fine della finestra incoerenti.")

        # 3) Decodifica la classe climatica (usando 'unknown' come fallback se il campo è assente).
        climate_value = self._value("climate", i)
        climate = (str(climate_value) if climate_value is not None else "unknown")
        if isinstance(climate_value, (bytes, np.bytes_)):
            climate = climate_value.decode("utf-8")

        # 4) Se è presente il sidecar JSON, verifica la piena coerenza di CSV sorgente, date, area e clima.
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

        # 5) Compone il sample_id completo (<cartella_split>/<file.npz>:<i>) e restituisce RawWindow.
        prefix = self.root.parent.name if self.root.is_file() else self.root.name
        return RawWindow(h, f, t, hm, fm, tm, po, hd, fd, td, climate, self.area,
                         f"{prefix}/{self.position_id(i)}", csv, has_target)