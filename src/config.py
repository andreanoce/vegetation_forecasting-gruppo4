import os
from pathlib import Path
from typing import Union

# Percorso principale del progetto (risale automaticamente dalla cartella src/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _resolve_data_dir() -> Path:
    """
    Cerca automaticamente la cartella principale dei dati (quella che contiene gli split)
    controllando nell'ordine: variabile d'ambiente GREENEARTHNET_DATA_DIR, DATA/, DATA/DATA/, data/.
    """
    env_dir = os.getenv("GREENEARTHNET_DATA_DIR")
    if env_dir:
        p = Path(env_dir).expanduser().resolve()
        for sub in (p, p / "DATA", p / "data"):
            if (sub / "train_multi_output_clear_sky").exists() or any(sub.glob("*.npz")):
                return sub
        return p

    candidates = [
        PROJECT_ROOT / "DATA",
        PROJECT_ROOT / "DATA" / "DATA",
        PROJECT_ROOT / "data",
        PROJECT_ROOT / "data" / "data",
        PROJECT_ROOT / "data" / "DATA",
    ]
    for candidate in candidates:
        if (candidate / "train_multi_output_clear_sky").exists():
            return candidate
    for candidate in candidates:
        if candidate.exists():
            return candidate

    return PROJECT_ROOT / "DATA"


DATA_DIR = _resolve_data_dir()

# Sottocartelle degli split ufficiali
TRAIN_DIR = DATA_DIR / "train_multi_output_clear_sky"
VAL_ID_DIR = DATA_DIR / "val_chopped_multi_output_clear_sky"
OOD_S_DIR = DATA_DIR / "ood-s_chopped_multi_output_clear_sky"
OOD_T_DIR = DATA_DIR / "ood-t_chopped_multi_output_clear_sky"

# File dello scaler ufficiale (calcolato SOLO sul train)
TRAIN_SCALER_PATH = TRAIN_DIR / "scaler.json"

# Statistiche ufficiali di DATA/train_multi_output_clear_sky/scaler.json integrate nel codice:
# garantiscono che il modello funzioni all'esame anche se viene fornita SOLO la cartella
# dell'Hidden Test Split senza la cartella di training.
OFFICIAL_TRAIN_SCALER_STATS = {
    "mode": "standardization_arcsinh",
    "eps": 1e-05,
    "mean": [
        1.2139132022857666,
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
        0.32982295751571655,
    ],
    "var": [
        2.172654151916504,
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
        0.025943659245967865,
    ],
    "target_mean": [
        0.4458666443824768,
        0.4958736300468445,
        0.32210686802864075,
    ],
    "target_var": [
        0.03155844286084175,
        0.014388944953680038,
        0.02436685748398304,
    ],
}

# ============================================================
# Requisiti della consegna
# ============================================================

HISTORY_CLEAR_SKY_STEPS = 3
FORECAST_CLEAR_SKY_STEPS = 3
QUANTILES = (0.1, 0.5, 0.9)


# ============================================================
# Configurazione sperimentale
# ============================================================

# Riproducibilità
SEED = 42

# Validazione temporale interna al training set ufficiale
TRAIN_CUTOFF_DATE = "2019-07-01"
VAL_START_DATE = "2019-07-08"

# Aree riservate alla validazione spaziale
SPATIAL_VAL_AREAS = {
    "29TPH.npz",  # Csb
    "30TYR.npz",  # Cfb
    "31TDH.npz",  # Csa
    "32TNR.npz",  # Cfa
    "32VMM.npz",  # Dfc
    "32VPP.npz",  # unknown
    "34TDQ.npz",  # Dfb
    "34TEL.npz",  # BSk
}

# Data augmentation opzionale, disattivata di default
CLIMATE_DROPOUT_PROB = 0.0
WEATHER_DROPOUT_PROB = 0.0

# Le 21 feature in ordine esatto come nei file .npz
FEATURE_NAMES = [
    "wind",                                # 0  - Meteo
    "humidity",                            # 1  - Meteo (può avere NaN)
    "solar_irradiance",                    # 2  - Meteo (può avere NaN)
    "rainfall",                            # 3  - Meteo (può avere NaN)
    "pressure",                            # 4  - Meteo (può avere NaN)
    "avg_temperature",                     # 5  - Meteo (può avere NaN)
    "min_temperature",                     # 6  - Meteo (può avere NaN)
    "max_temperature",                     # 7  - Meteo (può avere NaN)
    "thick_clouds",                        # 8  - Nubi
    "thin_clouds",                         # 9  - Nubi
    "clouds_shadows",                      # 10 - Nubi
    "day_of_year",                         # 11 - Temporale
    "day_of_year_fourier_sin_1",           # 12 - Temporale
    "day_of_year_fourier_cos_1",           # 13 - Temporale
    "day_of_year_fourier_sin_2",           # 14 - Temporale
    "day_of_year_fourier_cos_2",           # 15 - Temporale
    "day_of_year_fourier_sin_3",           # 16 - Temporale
    "day_of_year_fourier_cos_3",           # 17 - Temporale
    "target_history_avg_NDVI_clear_sky",   # 18 - Storico Indici (solo nei 3 giorni sereni)
    "target_history_avg_GNDVI_clear_sky",  # 19 - Storico Indici (solo nei 3 giorni sereni)
    "target_history_avg_EVI_clear_sky",    # 20 - Storico Indici (solo nei 3 giorni sereni)
]

# Indici di colonna utili nel preprocessing
WEATHER_COLS = list(range(0, 8))        # 0..7   (8 variabili meteo)
RAINFALL_COL = 3                        # 3      (variabile impulsiva: imputata a 0.0, mai forward-fill)
WEATHER_FFILL_COLS = [c for c in WEATHER_COLS if c != RAINFALL_COL]  # 7 variabili meteo continue
CLOUD_COLS = list(range(8, 11))         # 8..10  (3 variabili nubi)
TEMPORAL_COLS = list(range(11, 18))     # 11..17 (7 variabili calendario/Fourier)
COV_COLS = list(range(0, 18))           # 0..17  (18 covariate note nel passato e nel futuro)
HIST_TARGET_COLS = list(range(18, 21))  # 18..20 (3 indici satellitari passati)

# I 3 target da prevedere
TARGET_NAMES = [
    "avg_NDVI_clear_sky",
    "avg_GNDVI_clear_sky",
    "avg_EVI_clear_sky",
]

# Classi climatiche di Köppen presenti nel dataset ("unknown" all'indice 0 per gestire ood-s)
CLIMATE_CLASSES = [
    "unknown",
    "BSk",
    "Cfa",
    "Cfb",
    "Csa",
    "Csb",
    "Dfa",
    "Dfb",
    "Dfc",
]
CLIMATE_TO_IDX = {c: i for i, c in enumerate(CLIMATE_CLASSES)}

SPLIT_SUBFOLDER_NAMES = {
    "train": "train_multi_output_clear_sky",
    "train_val": "train_multi_output_clear_sky",
    "train_val_s": "train_multi_output_clear_sky",
    "train_val_t": "train_multi_output_clear_sky",
    "val_id": "val_chopped_multi_output_clear_sky",
    "id": "val_chopped_multi_output_clear_sky",
    "ood_s": "ood-s_chopped_multi_output_clear_sky",
    "ood-s": "ood-s_chopped_multi_output_clear_sky",
    "ood_t": "ood-t_chopped_multi_output_clear_sky",
    "ood-t": "ood-t_chopped_multi_output_clear_sky",
}


def resolve_dataset_folder(
    split: str = "train",
    data_dir: Union[str, Path, None] = None,
) -> Path:
    """
    Trova automaticamente la cartella contenente i file .npz per qualunque split
    o percorso esterno (es. Hidden Test Set fornito dai docenti all'esame).
    """
    # 1. Se è stato passato esplicitamente data_dir
    if data_dir is not None:
        p = Path(data_dir).expanduser()
        if not p.is_absolute() and not p.exists():
            for base in (PROJECT_ROOT, DATA_DIR):
                if (base / p).exists():
                    p = base / p
                    break
        p = p.resolve()
        # Se data_dir punta alla cartella padre DATA/ e split è uno split noto, scende nella sottocartella
        if split in SPLIT_SUBFOLDER_NAMES and (p / SPLIT_SUBFOLDER_NAMES[split]).exists():
            return (p / SPLIT_SUBFOLDER_NAMES[split]).resolve()
        return p

    # 2. Se 'split' è uno dei nomi standard, mappa alla sottocartella dentro DATA_DIR
    if split in SPLIT_SUBFOLDER_NAMES:
        return (DATA_DIR / SPLIT_SUBFOLDER_NAMES[split]).resolve()

    # 3. Altrimenti tratta 'split' stesso come il percorso o il nome di una cartella custom
    custom_path = Path(split).expanduser()
    for candidate in (custom_path, PROJECT_ROOT / custom_path, DATA_DIR / custom_path):
        if candidate.exists():
            return candidate.resolve()

    raise FileNotFoundError(
        f"Impossibile trovare la cartella dati per split='{split}', data_dir='{data_dir}'."
    )