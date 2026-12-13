"""Configurazione condivisa di GreenEarthNet."""

import os
from pathlib import Path
from typing import Union

# Directory radice del repository.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

def _resolve_data_dir() -> Path:
    """Individua la root dei dati, senza percorsi personali nel codice."""
    # 1) Priorità massima alla variabile d'ambiente GREENEARTHNET_DATA_DIR, se impostata.
    env_dir = os.getenv("GREENEARTHNET_DATA_DIR")
    if env_dir:
        base = Path(env_dir).expanduser().resolve()
        # Accetta sia la cartella DATA diretta sia la sua directory padre.
        for candidate in (base, base / "DATA", base / "data"):
            if (candidate / "train_multi_output_clear_sky").is_dir():
                return candidate.resolve()
        return base

    # 2) In alternativa cerca nelle posizioni standard dentro la root del progetto.
    candidates = (
        PROJECT_ROOT / "DATA", PROJECT_ROOT / "DATA" / "DATA",
        PROJECT_ROOT / "data", PROJECT_ROOT / "data" / "data",
        PROJECT_ROOT / "data" / "DATA",
    )
    for candidate in candidates:
        if (candidate / "train_multi_output_clear_sky").is_dir():
            return candidate.resolve()
    # 3) Fallback: prima cartella esistente tra i candidati, oppure PROJECT_ROOT/DATA di default.
    return next((p.resolve() for p in candidates if p.exists()), candidates[0])

# Percorsi standard degli split ufficiali e del file scaler del train.
DATA_DIR = _resolve_data_dir()
TRAIN_DIR = DATA_DIR / "train_multi_output_clear_sky"
VAL_ID_DIR = DATA_DIR / "val_chopped_multi_output_clear_sky"
OOD_S_DIR = DATA_DIR / "ood-s_chopped_multi_output_clear_sky"
OOD_T_DIR = DATA_DIR / "ood-t_chopped_multi_output_clear_sky"
TRAIN_SCALER_PATH = TRAIN_DIR / "scaler.json"

# Statistiche ufficiali, conservate anche per l'inferenza senza il train,
# si riferiscono al train ufficiale completo (standardization_arcsinh).
# Nella campagna scientifica si usa invece lo scaler fit-only calcolato al passo init.
OFFICIAL_TRAIN_SCALER_STATS = {'mode': 'standardization_arcsinh',
 'eps': 1e-05,
 'mean': [1.2139132022857666,
          67.80590057373047,
          194.1165771484375,
          1.323722004890442,
          1017.3636474609375,
          16.55371856689453,
          10.552539825439453,
          22.80225944519043,
          1.5689082145690918,
          0.25308844447135925,
          0.2521192729473114,
          189.199462890625,
          -0.0837719514966011,
          -0.21200630068778992,
          0.06385001540184021,
          0.04765471816062927,
          0.0020538107492029667,
          -0.0029850995633751154,
          0.45241883397102356,
          0.5004316568374634,
          0.32982295751571655],
 'var': [2.172654151916504,
         219.9534454345703,
         6736.53369140625,
         15.954388618469238,
         46.42384719848633,
         38.653804779052734,
         32.21056365966797,
         50.6682014465332,
         74.12352752685547,
         9.575299263000488,
         3.6207869052886963,
         8418.0556640625,
         0.46915489435195923,
         0.47888070344924927,
         0.49034827947616577,
         0.5033038854598999,
         0.5003538131713867,
         0.4996330738067627,
         0.03227420151233673,
         0.014399804174900055,
         0.025943659245967865],
 'target_mean': [0.4458666443824768, 0.4958736300468445, 0.32210686802864075],
 'target_var': [0.03155844286084175, 0.014388944953680038, 0.02436685748398304]}

# Requisiti della consegna: 3 osservazioni clear-sky storiche, 3 step target, 3 quantili (intervallo 80%).
HISTORY_CLEAR_SKY_STEPS = 3
FORECAST_CLEAR_SKY_STEPS = 3
QUANTILES = (0.1, 0.5, 0.9)

# Configurazione sperimentale (P.1)
SEED = 42
# Si usano solo le aree con terreno coltivabile >= 60%, elenco fornito dai docenti.
# La validation interna e' temporale e vale circa il 20% delle finestre filtrate:
#   fit = finestre che terminano prima di TRAIN_CUTOFF_DATE,
#   validation = finestre che iniziano da VAL_START_DATE (7 giorni dopo, nessuna sovrapposizione);
#   le finestre a cavallo del taglio sono escluse;
# La validation e' divisa a meta' per finestra: selection (early stopping, iperparametri)
#   e calibration (calibrazione post-hoc dei quantili, banca Ridge), con hash di (seed, area, indice).
TRAIN_TILES_PATH = PROJECT_ROOT / "configs" / "train_tiles_crop60.txt"


def _read_train_tiles(path: Path) -> frozenset[str]:
    # Legge i codici tile e aggiunge l'estensione '.npz'.
    lines = (line.strip() for line in path.read_text(encoding="utf-8").splitlines())
    tiles = frozenset(f"{line}.npz" for line in lines if line and not line.startswith("#"))
    if not tiles:
        raise ValueError(f"Elenco delle aree di training vuoto: {path}")
    return tiles


# Insieme immutabile dei file .npz ammessi in training e parametri dello split temporale interno.
TRAIN_AREAS = _read_train_tiles(TRAIN_TILES_PATH)
TRAIN_CUTOFF_DATE = "2019-05-06"
VAL_START_DATE = "2019-05-13"
CALIBRATION_FRACTION_OF_VAL = 0.5
SPLIT_SEED = 42
# Probabilità di dropout di default su clima e meteo durante il training (0.0 = disattivo).
CLIMATE_DROPOUT_PROB = 0.0
WEATHER_DROPOUT_PROB = 0.0
# Modalità predefinita dello scaler: statistiche stimate esclusivamente sulla partizione fit.
DEFAULT_SCALER_MODE = "fit_only"

# Ordine ufficiale nei metadati JSON: 8 meteo + 3 nuvole + 7 temporali + 3 VI storici = 21 feature.
FEATURE_NAMES = ['wind',
 'humidity',
 'solar_irradiance',
 'rainfall',
 'pressure',
 'avg_temperature',
 'min_temperature',
 'max_temperature',
 'thick_clouds',
 'thin_clouds',
 'clouds_shadows',
 'day_of_year',
 'day_of_year_fourier_sin_1',
 'day_of_year_fourier_cos_1',
 'day_of_year_fourier_sin_2',
 'day_of_year_fourier_cos_2',
 'day_of_year_fourier_sin_3',
 'day_of_year_fourier_cos_3',
 'target_history_avg_NDVI_clear_sky',
 'target_history_avg_GNDVI_clear_sky',
 'target_history_avg_EVI_clear_sky']
TARGET_NAMES = ['avg_NDVI_clear_sky', 'avg_GNDVI_clear_sky', 'avg_EVI_clear_sky']

# Gruppi di indici posizionali all'interno delle 21 feature.
WEATHER_COLS = list(range(8))
RAINFALL_COL = 3
WEATHER_FFILL_COLS = [c for c in WEATHER_COLS if c != RAINFALL_COL]
CLOUD_COLS = list(range(8, 11))
TEMPORAL_COLS = list(range(11, 18))
COV_COLS = list(range(18))
HIST_TARGET_COLS = list(range(18, 21))

# Vocabolario ordinato delle classi climatiche Köppen (indice 0 riservato a 'unknown' / fallback).
CLIMATE_CLASSES = ["unknown", "BSk", "Cfa", "Cfb", "Csa", "Csb", "Dfa", "Dfb", "Dfc"]
CLIMATE_TO_IDX = {c: i for i, c in enumerate(CLIMATE_CLASSES)}

# Split appartenenti alla famiglia training (devono puntare esclusivamente a TRAIN_DIR).
TRAIN_FAMILY_SPLITS = frozenset({"train", "train_val"})
# Mappatura tra nomi canonici/alias degli split e relative sottocartelle dentro DATA_DIR.
SPLIT_SUBFOLDER_NAMES = {
    "train": TRAIN_DIR.name,
    "train_val": TRAIN_DIR.name,
    "val_id": VAL_ID_DIR.name,
    "id": VAL_ID_DIR.name,
    "ood_s": OOD_S_DIR.name,
    "ood-s": OOD_S_DIR.name,
    "ood_t": OOD_T_DIR.name,
    "ood-t": OOD_T_DIR.name,
}


def _resolve_explicit_path(value: Union[str, Path]) -> Path:
    # Risolve un percorso esplicito: se relativo e non trovato nella CWD, lo cerca sotto PROJECT_ROOT e DATA_DIR.
    p = Path(value).expanduser()
    if not p.is_absolute() and not p.exists():
        for base in (PROJECT_ROOT, DATA_DIR):
            if (base / p).exists():
                p = base / p
                break
    return p.resolve()


def resolve_dataset_folder(
    split: str = "train", data_dir: Union[str, Path, None] = None,
) -> Path:
    """Gli split noti puntano solo alle directory ufficiali configurate.
    Per inferenza su dati esterni utilizzare split='custom' e data_dir,
    oppure passare il percorso come split."""
    split = str(split)
    if split in SPLIT_SUBFOLDER_NAMES:
        name = SPLIT_SUBFOLDER_NAMES[split]
        expected = (DATA_DIR / name).resolve()
        # Impedisce che train/train_val vengano deviati su split di valutazione.
        if split in TRAIN_FAMILY_SPLITS:
            eval_dirs = {p.resolve() for p in (VAL_ID_DIR, OOD_S_DIR, OOD_T_DIR)}
            if expected != TRAIN_DIR.resolve() or expected in eval_dirs:
                raise ValueError("La directory train coincide con uno split di valutazione.")
        # Se viene passato anche data_dir per uno split noto, verifica che coincida esattamente con expected.
        if data_dir is not None:
            candidate = _resolve_explicit_path(data_dir)
            if candidate != expected and (candidate / name).is_dir():
                candidate = (candidate / name).resolve()
            if candidate != expected:
                raise ValueError(
                    f"Percorso non consentito per '{split}': {candidate}. "
                    f"Atteso: {expected}. Per inferenza esterna usare split='custom'."
                )
        return expected

    # Gestione di cartelle esterne: richiede esplicitamente split='custom' quando si usa data_dir.
    if data_dir is not None:
        if split != "custom":
            raise ValueError("Con data_dir esterno usare split='custom'.")
        return _resolve_explicit_path(data_dir)
    if split == "custom":
        raise ValueError("Lo split custom richiede data_dir.")
    # In alternativa consente di passare direttamente un percorso locale esistente come argomento `split`.
    candidate = _resolve_explicit_path(split)
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Split o percorso sconosciuto: {split}")