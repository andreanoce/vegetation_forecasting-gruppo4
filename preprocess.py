"""
preprocess.py - Preprocessing del dataset GreenEarthNet (previsione di NDVI, GNDVI, EVI).

File unico: l'unica dipendenza interna e' la lista delle classi climatiche di src/Eval, perche'
climate_idx deve usare la stessa numerazione. I nomi delle chiavi del batch usate in valutazione
(target_norm, target_raw, target_valid, last_clear_target_raw, climate_idx) e
ArcsinhScaler.inverse_transform_target sono quelli richiesti da src.Eval.evaluate_model.


  1. load_split()             legge i file <area>.npz / <area>.json di una cartella
  2. get_window_dates()       per ogni finestra: inizio, "oggi" (primo giorno futuro), fine
  3. temporal_split()         ordina le finestre per data e taglia 80/20 (train / validation)
                              SENZA shuffle, scartando le finestre a cavallo del taglio (gap)
  4. ArcsinhScaler.from_json() carica lo scaler ufficiale scaler.json dello split di train,
                              come richiesto dal README dei dati
  5. preprocess_window()      per ogni finestra:
                                a. normalizzazione arcsinh con lo scaler del passo 4
                                b. maschera: 1 = valore osservato, 0 = valore mancante
                                c. forward fill: ogni buco prende l'ultimo valore PASSATO
                                d. buchi prima della prima osservazione -> 0 (= media train)
                                e. target normalizzati + maschera dei target validi
  6. VegetationDataset        tiene in memoria tutte le finestre gia' preprocessate
  7. collate_batch()          padding delle sequenze di lunghezza diversa dentro il batch

SCELTE (Lezione 8 + DL_Project.pdf):
  - Nessuna feature nuova: si usano le 21 feature originali, come chiesto dai docenti.
  - Nessuna interpolazione: i buchi si riempiono solo con valori del passato (forward fill)
    e la maschera dice al modello quali valori sono veri e quali riempiti.
  - Nessun data leakage:
      * split cronologico, mai casuale, e nessuno shuffle prima del taglio;
      * le finestre si sovrappongono nel tempo (stride 4), quindi quelle a cavallo del
        taglio vengono scartate e si lascia un gap di GAP_DAYS giorni tra train e validation;
      * normalizzazione con le statistiche ufficiali del train (scaler.json), applicate
        identiche a validation e test (id, ood-s, ood-t), mai ricalcolate su di essi.
        README dei dati: "Utilizzare sempre le statistiche dello split di train, anche per
        validazione e test". Nota: scaler.json e' calcolato su tutto il train, quindi
        include anche il 20% di validation interna; e' solo media e varianza di 21 feature
        e 3 target, e non tocca in alcun modo gli split di test.
        In alternativa build_datasets(fit_scaler_on_train_part=True) ricalcola le
        statistiche solo sull'80% (validation interna completamente pulita).

Uso:
  python preprocess.py        # costruisce tutto e stampa i controlli
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.Eval.metrics import CLIMATE_CLASSES


DATA_ROOT = Path(__file__).resolve().parent / "DATA" / "DATA"
SPLIT_FOLDERS = {
    "train": DATA_ROOT / "train_multi_output_clear_sky",
    "id": DATA_ROOT / "val_chopped_multi_output_clear_sky",
    "ood_s": DATA_ROOT / "ood-s_chopped_multi_output_clear_sky",
    "ood_t": DATA_ROOT / "ood-t_chopped_multi_output_clear_sky",
}

TRAIN_FRACTION = 0.8      # 80% train, 20% validation (in ordine di tempo)
GAP_DAYS = 7              # giorni di distacco tra la fine del train e l'inizio della validation
SCALER_EPS = 1e-5         # stesso eps di scaler.json
MAX_ARCSINH = 15.0        # limite prima di sinh, per non andare in overflow in float32
HOLDOUT_SEED = 42         # scelta delle aree della validazione spaziale
CLIMATE_TO_IDX = {name: i for i, name in enumerate(CLIMATE_CLASSES)}

# Colonne degli indici di vegetazione passati dentro le 21 feature
VEGETATION_INDEX_COLUMNS = [
    "target_history_avg_NDVI_clear_sky",
    "target_history_avg_GNDVI_clear_sky",
    "target_history_avg_EVI_clear_sky",
]
TARGET_SHORT_NAMES = ["NDVI", "GNDVI", "EVI"]



@dataclass
class RawWindows:
    """Tutte le finestre di uno split, ancora grezze (valori originali, con NaN)."""
    feature_names: list[str]
    history: list[np.ndarray]          # per finestra: (giorni_storia, 21)
    future: list[np.ndarray]           # per finestra: (giorni_futuro, 21) meteo gia' "rumoroso"
    history_dates: list[np.ndarray]    # per finestra: date dei giorni di storia
    future_dates: list[np.ndarray]     # per finestra: date dei giorni futuri
    target: np.ndarray                 # (N, 3 passi, 3 indici)
    target_missing: np.ndarray         # (N, 3, 3) True = target mancante
    target_positions: np.ndarray       # (N, 3) posizione dei 3 giorni target dentro `future`
    area: np.ndarray                   # (N,) area geografica
    climate: np.ndarray                # (N,) classe climatica di Koppen

    def __len__(self) -> int:
        return len(self.target)

    def subset(self, indices: np.ndarray) -> "RawWindows":
        """Restituisce solo le finestre indicate, nell'ordine indicato."""
        pick = lambda items: [items[i] for i in indices]
        return RawWindows(
            self.feature_names,
            pick(self.history), pick(self.future),
            pick(self.history_dates), pick(self.future_dates),
            self.target[indices], self.target_missing[indices],
            self.target_positions[indices], self.area[indices], self.climate[indices],
        )


def load_split(folder: Path) -> RawWindows:
    """Legge tutti i file <area>.npz di una cartella e li unisce in un unico RawWindows.
    Il campo `future_noise` NON viene letto: e' il rumore aggiunto al meteo futuro per
    simulare una previsione, usarlo rivelerebbe il meteo reale (leakage)."""
    history, future, history_dates, future_dates = [], [], [], []
    target, target_missing, target_positions, area, climate = [], [], [], [], []
    feature_names = None

    for npz_path in sorted(Path(folder).glob("*.npz")):
        metadata = json.loads(npz_path.with_suffix(".json").read_text())
        if feature_names is None:
            feature_names = metadata["feature_names"]
        assert metadata["feature_names"] == feature_names, f"ordine feature diverso in {npz_path.name}"

        data = np.load(npz_path, allow_pickle=True)
        n_windows = len(data["target"])
        history += [np.asarray(x, dtype=np.float32) for x in data["history"]]
        future += [np.asarray(x, dtype=np.float32) for x in data["future"]]
        history_dates += [np.asarray(x).astype("datetime64[D]") for x in data["history_timestamps"]]
        future_dates += [np.asarray(x).astype("datetime64[D]") for x in data["future_timestamps"]]
        target.append(data["target"].astype(np.float32))
        target_missing.append(data["target_mask"].astype(bool))
        target_positions.append(data["future_target_positions"].astype(np.int64))
        area += [metadata["area"]] * n_windows
        climate += [str(c) for c in data["climate"]]

    if feature_names is None:
        raise FileNotFoundError(f"Nessun file .npz in {folder}")
    return RawWindows(
        feature_names, history, future, history_dates, future_dates,
        np.concatenate(target), np.concatenate(target_missing),
        np.concatenate(target_positions), np.array(area), np.array(climate),
    )



def get_window_dates(raw: RawWindows) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per ogni finestra restituisce tre date:
      start = primo giorno di storia
      today = primo giorno futuro (il momento in cui si fa la previsione)
      end   = ultimo giorno futuro (dopo l'ultimo target)"""
    start = np.array([d[0] for d in raw.history_dates], dtype="datetime64[D]")
    today = np.array([d[0] for d in raw.future_dates], dtype="datetime64[D]")
    end = np.array([d[-1] for d in raw.future_dates], dtype="datetime64[D]")
    return start, today, end



def temporal_split(raw: RawWindows, train_fraction: float = TRAIN_FRACTION,
                   gap_days: int = GAP_DAYS) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    1. Ordina TUTTE le finestre per data "today" (nessuno shuffle).
    2. La data di taglio e' quella della finestra che sta all'80% della lista ordinata.
    3. Train      = finestre che FINISCONO prima della data di taglio.
       Validation = finestre che INIZIANO almeno `gap_days` giorni dopo la data di taglio.
    Le finestre a cavallo vengono scartate: cosi' nessun giorno (meteo, indici o target)
    compare sia in train sia in validation, anche se le finestre si sovrappongono.
    Ritorna gli indici di train e validation, entrambi in ordine di tempo.
    """
    start, today, end = get_window_dates(raw)
    order = np.argsort(today, kind="stable")
    cut_date = today[order[int(len(order) * train_fraction)]]
    val_start_date = cut_date + np.timedelta64(gap_days, "D")

    train_idx = order[end[order] < cut_date]
    val_idx = order[start[order] >= val_start_date]

    info = dict(
        cut_date=str(cut_date), val_start_date=str(val_start_date),
        n_train=len(train_idx), n_val=len(val_idx),
        n_dropped=len(raw) - len(train_idx) - len(val_idx),
        train_period=(str(start[train_idx].min()), str(end[train_idx].max())),
        val_period=(str(start[val_idx].min()), str(end[val_idx].max())),
    )
    return train_idx, val_idx, info



class ArcsinhScaler:
    """
    Normalizzazione ufficiale "standardization_arcsinh":
        normalizzato = arcsinh((x - media) / sqrt(varianza + eps))
        originale    = sinh(normalizzato) * sqrt(varianza + eps) + media
    arcsinh comprime le code (pioggia, nubi) ed e' invertibile esattamente.
    I NaN restano NaN: vengono gestiti dopo, con maschera + forward fill.
    """

    def __init__(self, feature_mean, feature_var, target_mean, target_var, eps=SCALER_EPS):
        self.feature_mean = np.asarray(feature_mean, dtype=np.float64)
        self.feature_var = np.asarray(feature_var, dtype=np.float64)
        self.target_mean = np.asarray(target_mean, dtype=np.float64)
        self.target_var = np.asarray(target_var, dtype=np.float64)
        self.eps = eps
        self.feature_std = np.sqrt(self.feature_var + eps)
        self.target_std = np.sqrt(self.target_var + eps)

    @classmethod
    def fit(cls, raw_train: RawWindows) -> "ArcsinhScaler":
        """ALTERNATIVA allo scaler ufficiale (non usata di default).
        Stima media e varianza SOLO sulle finestre di train passate.
        Feature: su tutte le righe giornaliere (storia + futuro), ignorando i NaN,
        come e' stato fatto per scaler.json. Target: su tutti i target validi."""
        daily_rows = np.concatenate(raw_train.history + raw_train.future).astype(np.float64)
        targets = raw_train.target.astype(np.float64).reshape(-1, 3)
        valid = ~raw_train.target_missing.reshape(-1, 3) & ~np.isnan(targets)
        targets = np.where(valid, targets, np.nan)
        return cls(np.nanmean(daily_rows, 0), np.nanvar(daily_rows, 0),
                   np.nanmean(targets, 0), np.nanvar(targets, 0))

    @classmethod
    def from_json(cls, path: Path) -> "ArcsinhScaler":
        """Carica uno scaler nel formato di scaler.json. E' il metodo usato di default,
        con lo scaler.json ufficiale dello split di train."""
        cfg = json.loads(Path(path).read_text())
        return cls(cfg["mean"], cfg["var"], cfg["target_mean"], cfg["target_var"],
                   cfg.get("eps", SCALER_EPS))

    def to_json(self, path: Path) -> None:
        """Salva lo scaler (stesso formato di scaler.json), per riusarlo in valutazione."""
        Path(path).write_text(json.dumps(dict(
            mode="standardization_arcsinh", eps=self.eps,
            mean=self.feature_mean.tolist(), var=self.feature_var.tolist(),
            target_mean=self.target_mean.tolist(), target_var=self.target_var.tolist(),
        ), indent=2))

    def normalize_features(self, x: np.ndarray) -> np.ndarray:
        """x (..., 21) valori originali -> normalizzati. I NaN restano NaN."""
        return np.arcsinh((x - self.feature_mean) / self.feature_std).astype(np.float32)

    def normalize_targets(self, y: np.ndarray) -> np.ndarray:
        """y (..., 3) valori originali -> normalizzati."""
        return np.arcsinh((y - self.target_mean) / self.target_std).astype(np.float32)

    def denormalize_targets(self, y):
        """y (..., 3) normalizzati -> scala originale. Accetta numpy o torch.
        Per previsioni con quantili (..., 3 indici, 3 quantili) passare y.transpose(-1, -2)."""
        if isinstance(y, torch.Tensor):
            mean = torch.as_tensor(self.target_mean, dtype=y.dtype, device=y.device)
            std = torch.as_tensor(self.target_std, dtype=y.dtype, device=y.device)
            return torch.sinh(y) * std + mean
        return np.sinh(np.asarray(y, dtype=np.float64)) * self.target_std + self.target_mean

    def inverse_transform_target(self, y, target_axis: int | None = None):
        """Come denormalize_targets, ma con i 3 indici sull'asse `target_axis`: e' il metodo
        chiamato da src.Eval.evaluate_model sulle previsioni (B, 3 passi, 3 indici, Q).
        Default: -2 per array a 4 dimensioni (con i quantili), altrimenti -1."""
        if target_axis is None:
            target_axis = -2 if y.ndim == 4 else -1
        if y.shape[target_axis] != len(self.target_mean):
            raise ValueError(f"attesi {len(self.target_mean)} indici sull'asse {target_axis}, "
                             f"trovata shape {tuple(y.shape)}")
        lib = torch if isinstance(y, torch.Tensor) else np
        y = lib.clip(y, -MAX_ARCSINH, MAX_ARCSINH)
        out = self.denormalize_targets(lib.swapaxes(y, target_axis, -1))
        return lib.swapaxes(out, target_axis, -1)


def forward_fill(x: np.ndarray) -> np.ndarray:
    """Forward fill lungo il tempo su un array (giorni, colonne): ogni NaN prende
    l'ultimo valore osservato PRIMA di lui nella stessa colonna. Non usa mai valori
    successivi (niente backward fill), quindi non porta informazione dal futuro.
    I NaN prima della prima osservazione restano NaN."""
    n_days = len(x)
    observed = ~np.isnan(x)
    last_observed_day = np.where(observed, np.arange(n_days)[:, None], 0)
    last_observed_day = np.maximum.accumulate(last_observed_day, axis=0)
    return x[last_observed_day, np.arange(x.shape[1])]


def last_observed_indices(history: np.ndarray, feature_names: list[str]) -> np.ndarray:
    """(3,) ultimo NDVI, GNDVI, EVI osservato nella storia, in scala originale
    (NaN se mai osservato). E' la previsione della baseline di persistenza, serve per il MASE."""
    columns = [feature_names.index(c) for c in VEGETATION_INDEX_COLUMNS]
    values = history[:, columns]
    result = np.full(len(columns), np.nan, dtype=np.float32)
    for j in range(len(columns)):
        observed_days = np.flatnonzero(~np.isnan(values[:, j]))
        if len(observed_days):
            result[j] = values[observed_days[-1], j]
    return result


def preprocess_window(raw: RawWindows, i: int, scaler: ArcsinhScaler) -> dict:
    """Trasforma la finestra i in array puliti, senza NaN."""
    history, future = raw.history[i], raw.future[i]
    n_history_days = len(history)

    # Storia e futuro uniti in un'unica sequenza di giorni consecutivi: cosi' il forward
    # fill puo' portare l'ultimo indice osservato anche nei giorni futuri (dove gli indici
    # sono sconosciuti per definizione), sempre usando solo il passato.
    sequence = np.concatenate([history, future], axis=0)

    # a. Normalizzazione con lo scaler del train (i NaN restano NaN)
    normalized = scaler.normalize_features(sequence)

    # b. Maschera: 1 = valore realmente osservato quel giorno, 0 = mancante
    observed = (~np.isnan(normalized)).astype(np.float32)

    # c. Forward fill: i giorni mancanti prendono l'ultimo valore osservato
    filled = forward_fill(normalized)

    # d. Mancanti prima di qualunque osservazione -> 0, cioe' la media del train
    filled = np.nan_to_num(filled, nan=0.0).astype(np.float32)

    # e. Target: normalizzati per la loss, originali per le metriche, piu' la maschera
    target_raw = raw.target[i]
    target_valid = ~raw.target_missing[i] & ~np.isnan(target_raw)
    target_raw = np.nan_to_num(target_raw, nan=0.0)

    return dict(
        history=filled[:n_history_days],                  # (giorni_storia, 21)
        history_observed=observed[:n_history_days],       # (giorni_storia, 21)
        future=filled[n_history_days:],                   # (giorni_futuro, 21)
        future_observed=observed[n_history_days:],        # (giorni_futuro, 21)
        target_positions=raw.target_positions[i],         # (3,)
        target_norm=scaler.normalize_targets(target_raw), # (3, 3) normalizzati
        target_raw=target_raw.astype(np.float32),         # (3, 3) scala originale
        target_valid=target_valid.astype(np.float32),     # (3, 3) 1 = target disponibile
        last_clear_target_raw=last_observed_indices(history, raw.feature_names),  # (3,)
        climate_idx=CLIMATE_TO_IDX.get(raw.climate[i], 0),    # 0 = "unknown"
    )



class VegetationDataset(Dataset):
    """Preprocessa tutte le finestre UNA volta sola alla creazione e le tiene in memoria:
    durante il training non si rifa' nessun calcolo, quindi la CPU non rallenta la GPU."""

    def __init__(self, raw: RawWindows, scaler: ArcsinhScaler):
        self.samples = [preprocess_window(raw, i, scaler) for i in range(len(raw))]
        self.feature_names = raw.feature_names   # ordine delle 21 colonne di history/future
        self.area = raw.area
        self.climate = raw.climate

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> dict:
        return self.samples[i]



def pad_sequences(sequences: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
    """Aggiunge zeri in fondo fino alla sequenza piu' lunga DEL BATCH.
    Ritorna (sequenze (B, T, F), padding (B, T) con True = giorno aggiunto)."""
    lengths = torch.tensor([len(s) for s in sequences])
    max_len, n_features = int(lengths.max()), sequences[0].shape[1]
    padded = torch.zeros(len(sequences), max_len, n_features)
    for k, s in enumerate(sequences):
        padded[k, : len(s)] = torch.from_numpy(s)
    is_padding = torch.arange(max_len)[None, :] >= lengths[:, None]
    return padded, is_padding


def collate_batch(batch: list[dict]) -> dict:
    history, history_padding = pad_sequences([b["history"] for b in batch])
    history_observed, _ = pad_sequences([b["history_observed"] for b in batch])
    future, future_padding = pad_sequences([b["future"] for b in batch])
    future_observed, _ = pad_sequences([b["future_observed"] for b in batch])
    stack = lambda key, dtype=torch.float32: torch.as_tensor(
        np.stack([b[key] for b in batch]), dtype=dtype)
    return dict(
        history=history, history_observed=history_observed, history_padding=history_padding,
        future=future, future_observed=future_observed, future_padding=future_padding,
        target_positions=stack("target_positions", torch.long),
        target_norm=stack("target_norm"), target_raw=stack("target_raw"),
        target_valid=stack("target_valid"),
        last_clear_target_raw=stack("last_clear_target_raw"),
        climate_idx=stack("climate_idx", torch.long),
    )


def make_loader(dataset: Dataset, batch_size: int = 256, shuffle: bool = False) -> DataLoader:
    """Lo shuffle si usa solo per il DataLoader di train, DOPO lo split: mescola l'ordine
    dei batch, non sposta finestre tra train e validation."""
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_batch)



def build_datasets(include_official_splits: bool = False,
                   train_fraction: float = TRAIN_FRACTION, gap_days: int = GAP_DAYS,
                   fit_scaler_on_train_part: bool = False,
                   holdout_areas: float = 0.0) -> dict:
    """Esegue i passi 1-6 e restituisce scaler, dataset e informazioni sullo split.
    Scaler: di default quello ufficiale scaler.json del train (README dei dati);
    con fit_scaler_on_train_part=True viene ricalcolato solo sull'80% di train.
    Con include_official_splits=True prepara anche id, ood_s, ood_t con LO STESSO
    scaler del train (mai ricalcolato sugli split di valutazione).
    Con holdout_areas > 0 quella frazione di aree esce da train e val e diventa "val_space"
    (validazione spaziale, imita ood-s): tutte le finestre di aree mai viste in training."""
    raw = load_split(SPLIT_FOLDERS["train"])                             # 1
    raw_space, held_out = None, []
    if holdout_areas > 0:
        areas = np.unique(raw.area)
        n_out = min(max(1, round(len(areas) * holdout_areas)), len(areas) - 1)
        rng = np.random.default_rng(HOLDOUT_SEED)
        held_out = sorted(rng.choice(areas, n_out, replace=False).tolist())
        is_out = np.isin(raw.area, held_out)
        raw_space, raw = raw.subset(np.flatnonzero(is_out)), raw.subset(np.flatnonzero(~is_out))
    train_idx, val_idx, split_info = temporal_split(raw, train_fraction, gap_days)  # 2-3
    raw_train, raw_val = raw.subset(train_idx), raw.subset(val_idx)
    if fit_scaler_on_train_part:                                         # 4
        scaler = ArcsinhScaler.fit(raw_train)
    else:
        scaler = ArcsinhScaler.from_json(SPLIT_FOLDERS["train"] / "scaler.json")

    result = dict(scaler=scaler, split_info=split_info,
                  train=VegetationDataset(raw_train, scaler),            # 5-6
                  val=VegetationDataset(raw_val, scaler))
    if raw_space is not None:
        split_info.update(n_val_space=len(raw_space), holdout_areas=held_out)
        result["val_space"] = VegetationDataset(raw_space, scaler)
    if include_official_splits:
        for name in ("id", "ood_s", "ood_t"):
            result[name] = VegetationDataset(load_split(SPLIT_FOLDERS[name]), scaler)
    return result



if __name__ == "__main__":
    import time

    t0 = time.time()
    data = build_datasets()
    scaler, info = data["scaler"], data["split_info"]
    print(f"Preprocessing completato in {time.time() - t0:.0f}s\n")

    print("Split cronologico:")
    print(f"  taglio al {info['cut_date']}, validation dal {info['val_start_date']} (gap {GAP_DAYS} giorni)")
    print(f"  train      {info['n_train']:6d} finestre  {info['train_period'][0]} -> {info['train_period'][1]}")
    print(f"  validation {info['n_val']:6d} finestre  {info['val_period'][0]} -> {info['val_period'][1]}")
    print(f"  scartate   {info['n_dropped']:6d} finestre a cavallo del taglio")
    assert info["train_period"][1] < info["val_period"][0], "train e validation si sovrappongono!"

    # Informativo: quanto cambierebbero le statistiche ricalcolandole solo sull'80% di train
    raw_all = load_split(SPLIT_FOLDERS["train"])
    train_idx, _, _ = temporal_split(raw_all)
    refit = ArcsinhScaler.fit(raw_all.subset(train_idx))
    print("\nScaler usato: scaler.json ufficiale. Confronto con uno ricalcolato sull'80%:")
    print(f"  max differenza delle medie feature (in deviazioni std): "
          f"{np.max(np.abs(refit.feature_mean - scaler.feature_mean) / scaler.feature_std):.3f}")
    print(f"  max differenza delle medie target  (in deviazioni std): "
          f"{np.max(np.abs(refit.target_mean - scaler.target_mean) / scaler.target_std):.3f}")

    # La normalizzazione dei target deve essere invertibile esattamente
    example = np.array([[0.2, 0.4, 0.1], [0.7, 0.6, 0.5]])
    assert np.allclose(scaler.denormalize_targets(scaler.normalize_targets(example)), example, atol=1e-5)

    batch = next(iter(make_loader(data["train"], batch_size=4, shuffle=True)))
    print("\nEsempio di batch:")
    for key, value in batch.items():
        print(f"  {key:18s} {str(tuple(value.shape)):14s} {value.dtype}")
    # last_clear_target_raw puo' contenere NaN di proposito (indice mai osservato): lo escludo
    model_inputs = [k for k in batch if k != "last_clear_target_raw" and batch[k].is_floating_point()]
    assert all(torch.isfinite(batch[k]).all() for k in model_inputs), "ci sono ancora NaN!"
    print("\nTutti i controlli superati.")
