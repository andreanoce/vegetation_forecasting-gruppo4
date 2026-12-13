"""Dataset e DataLoader PyTorch per il preprocessing comune."""

import hashlib
import warnings
from pathlib import Path
from typing import Any, Union
import numpy as np
import torch
from src import config
from torch.utils.data import DataLoader, Dataset
from src.config import (
    SEED, FEATURE_NAMES, WEATHER_COLS, CLIMATE_DROPOUT_PROB, WEATHER_DROPOUT_PROB,
    TRAIN_FAMILY_SPLITS, SPLIT_SUBFOLDER_NAMES, resolve_dataset_folder,
)
from src.preprocessing.preprocessing import apply_weather_sensor_dropout, preprocess_window
from src.preprocessing.raw_data import RawArea, RawWindow, checked_source_file, find_npz_files
from src.preprocessing.scaler import ArcsinhScaler
from src.preprocessing.splitting import PARTITIONS_BY_SPLIT, SplitPolicy, _to_iso_date
from src.core.paths import paths_overlap

_find_npz_files = find_npz_files
# Split di valutazione ufficiali (val_id, ood_s, ood_t e relativi alias), esclusa la famiglia train.
_OFFICIAL_SPLITS = SPLIT_SUBFOLDER_NAMES.keys() - TRAIN_FAMILY_SPLITS

def _check_external_eval_path(path):
    # Impedisce che uno split 'custom' punti o si sovrapponga agli split ufficiali di valutazione.
    resolved = path.resolve()
    for folder in (config.VAL_ID_DIR, config.OOD_S_DIR, config.OOD_T_DIR):
        official = folder.resolve()
        if paths_overlap(resolved, official):
            raise ValueError("Percorso di uno split ufficiale: usare il Final Protocol dopo il doppio freeze.")


class GreenEarthNetDataset(Dataset):
    """Carica solo le finestre richieste; preprocessing lazy e cache opzionale.
    Passare sempre lo stesso scaler del training, anche in validation.
    Gli split interni provengono esclusivamente dal train ufficiale. Per
    inferenza su una cartella/file esterno usare data_dir (split='custom').
    I dati custom vengono letti per inferenza, con pickle disabilitato per
    default. RawArea legge gli array autorizzati prima del filtro per finestra.
    Per la validation interna usare soltanto il subset selection fino al freeze."""

    def __init__(
        self, split: Union[str, Path, None] = None,
        data_dir: Union[str, Path, None] = None,
        scaler: ArcsinhScaler | None = None,
        policy: SplitPolicy | None = None,
        climate_dropout_prob: float = CLIMATE_DROPOUT_PROB,
        weather_dropout_prob: float = WEATHER_DROPOUT_PROB,
        cache_in_ram: bool | None = None,
        *,
        allow_official_evaluation: bool = False,
        trusted_custom_npz: bool = False,
    ):
        super().__init__()
        # Determina il nome canonico dello split: 'custom' se è stato fornito data_dir senza split, altrimenti 'train'.
        self.split = ("custom" if data_dir is not None else "train") if split is None else str(split)
        is_official = self.split in _OFFICIAL_SPLITS
        # Blocca l'accesso agli split ufficiali (val_id, ood_s, ood_t) se non autorizzato esplicitamente dal Final Protocol.
        if is_official and allow_official_evaluation is not True:
            raise ValueError("Split ufficiale riservato al Final Protocol dopo il doppio freeze.")

        # Classifica lo split in una delle tre famiglie: train interno, valutazione ufficiale o dati esterni custom.
        self.is_training = self.split == "train"
        is_train_family = self.split in TRAIN_FAMILY_SPLITS
        is_custom = not (is_train_family or is_official)
        if trusted_custom_npz and not is_custom:
            raise ValueError("La dichiarazione di fiducia è riservata agli NPZ custom.")

        self.policy = policy or SplitPolicy()
        # Una sola istanza coerente tra fit, validation e inferenza.
        # ArcsinhScaler() resta disponibile come scelta esplicita dello scaler ufficiale.
        if scaler is None:
            raise ValueError("Specificare lo scaler del training: official o fit_only. "
                             "Non viene scelto implicitamente uno scaler per il Dataset.")
        self.scaler = scaler
        # Sugli split di training verifica che lo scaler sia compatibile con la SplitPolicy attiva.
        if is_train_family:
            self.scaler.validate_for_policy(self.policy)

        # Valida le probabilità di dropout e le attiva esclusivamente durante il training (`split == 'train'`).
        for name, value in (("climate_dropout_prob", climate_dropout_prob),
                            ("weather_dropout_prob", weather_dropout_prob)):
            if not 0 <= value <= 1:
                raise ValueError(f"{name} deve appartenere a [0, 1].")
        self.climate_dropout_prob = climate_dropout_prob if self.is_training else 0.0
        self.weather_dropout_prob = weather_dropout_prob if self.is_training else 0.0

        # Cache opzionale dei campioni già preprocessati (disattiva di default per contenere l'uso di RAM).
        self.cache_in_ram = False if cache_in_ram is None else bool(cache_in_ram)
        self._cache: dict[int, dict[str, Any]] = {}
        self.feature_names = list(FEATURE_NAMES)

        # Risolve la cartella/file sorgente e controlla i percorsi esterni contro eventuali leakage o symlink non sicuri.
        folder = resolve_dataset_folder(self.split, data_dir)
        if is_custom:
            _check_external_eval_path(folder)
        paths = find_npz_files(folder, trusted_root=None if is_custom else folder)
        if is_custom:
            for path in paths:
                _check_external_eval_path(path)
                checked_source_file(path, folder)
        # Nel train ufficiale verifica che siano presenti su disco tutte le aree richieste dalla policy crop60.
        if is_train_family and (missing := self.policy.train_areas - {p.name for p in paths}):
            raise ValueError(f"Aree di training mancanti nel train ufficiale: {sorted(missing)}")

        # Raccolta delle finestre grezze filtrate per area e partizione, con controllo unicità.
        self._windows: list[RawWindow] = []
        self.sample_ids: list[str] = []
        self.is_spatial_val: list[bool] = []
        self.semantic_keys: list[tuple | None] = []
        self.partitions: list[str] = []
        seen_keys = set()
        self.semantic_collisions = 0
        for path in paths:
            # Aree fuori dall'elenco crop >= 60%: escluse senza nemmeno caricarle.
            if is_train_family and path.name not in self.policy.train_areas:
                continue
            # Per dati custom: modalità sola inferenza, validazione meno rigida e pickle bloccato salvo fiducia esplicita.
            area = RawArea(path, folder, strict=not is_custom, inference_only=is_custom,
                           trusted_pickle=not is_custom or trusted_custom_npz is True)
            for i in range(len(area)):
                # Sugli split di training filtra le finestre in base alla partizione temporale ('fit', 'selection', 'calibration').
                partition = area.partition(i, self.policy) if is_train_family else self.split
                if is_train_family and partition not in PARTITIONS_BY_SPLIT[self.split]:
                    continue
                w = area.window(i)
                # Controlla collisioni di chiave semantica: errore fatale nel train interno, warning negli altri split.
                if w.semantic_key is not None:
                    if w.semantic_key in seen_keys:
                        self.semantic_collisions += 1
                        if is_train_family:
                            raise ValueError(f"Chiave semantica ripetuta nel train interno: {w.sample_id}")
                    seen_keys.add(w.semantic_key)
                self._windows.append(w)
                self.sample_ids.append(w.sample_id)
                self.semantic_keys.append(w.semantic_key)
                self.is_spatial_val.append(False)  # nessuna validation spaziale nel protocollo.
                self.partitions.append(partition)

        if self.semantic_collisions:
            warnings.warn(
                f"Split {self.split}: {self.semantic_collisions} finestre con chiave semantica ripetuta. "
                "Gli ID posizionali restano univoci; tutte le finestre distribuite sono conservate.",
                RuntimeWarning, stacklevel=2)
        if not self._windows:
            raise ValueError(f"Nessuna finestra selezionata per split '{self.split}'.")
        if len(set(self.sample_ids)) != len(self.sample_ids):
            raise ValueError("Identificativi posizionali duplicati.")

        # In training con scaler fit-only, gli ID caricati devono coincidere esattamente con quelli dello scaler.
        if self.is_training and self.scaler.source == "fit_only":
            fp = hashlib.sha256()
            for sample_id in self.sample_ids:
                fp.update(f"{sample_id.split('/', 1)[1]}:fit\n".encode("utf-8"))
            provenance = self.scaler.provenance
            if provenance["fit_windows"] != len(self._windows) or provenance["fit_id_sha256"] != fp.hexdigest():
                raise ValueError("Lo scaler fit-only non corrisponde agli ID del fit corrente.")

        # Metadati vettoriali per area e clima di ciascuna finestra.
        self.area = np.array([w.area for w in self._windows])
        self.climate = np.array([w.climate for w in self._windows])
        # Alias degli attributi usati nel lavoro precedente, senza copie degli array.
        self.histories = [w.history for w in self._windows]
        self.futures = [w.future for w in self._windows]
        self.targets = [w.target for w in self._windows]
        self.target_masks = [w.target_mask for w in self._windows]
        self.ftps = [w.positions for w in self._windows]
        self.climates = self.climate.tolist()

    def __len__(self) -> int:
        return len(self._windows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        # Recupera dalla cache RAM oppure esegue il preprocessing deterministico della singola finestra.
        if self.cache_in_ram and idx in self._cache:
            base = self._cache[idx]
        else:
            w = self._windows[idx]
            base = preprocess_window(w.history, w.future, w.target if w.has_target else None,
                                     w.positions, w.climate, self.scaler, w.target_mask,
                                     history_mask=w.history_mask, future_mask=w.future_mask)
            base["is_spatial_val"] = self.is_spatial_val[idx]
            if self.cache_in_ram:
                self._cache[idx] = base

        # Applica le regolarizzazioni stocastiche on-the-fly attive solo in training senza modificare la cache.
        item = base
        if self.climate_dropout_prob > 0 and torch.rand(()).item() < self.climate_dropout_prob:
            # Sostituisce la classe climatica con indice 0 ('unknown') per simulare climi non visti in OOD.
            item = dict(item)
            item["climate_idx"] = np.int64(0)
        if self.weather_dropout_prob > 0:
            # Maschera casualmente singoli canali meteo (0..7) come se il sensore fosse assente.
            mask = (torch.rand(len(WEATHER_COLS)) < self.weather_dropout_prob).numpy()
            item = apply_weather_sensor_dropout(item, mask)
        return item


def collate_greenearthnet(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Padding a destra; True nelle valid_mask = giorno reale, observed = osservato."""
    if not batch:
        raise ValueError("Batch vuoto.")
    result = {}
    # 1) Sequenze giornaliere a lunghezza variabile (history e future): padding a destra con zeri fino al max del batch.
    for prefix in ("history", "future"):
        lengths = torch.tensor([len(s[f"{prefix}_seq"]) for s in batch], dtype=torch.long)
        max_len = int(lengths.max())
        seq = torch.zeros((len(batch), max_len, batch[0][f"{prefix}_seq"].shape[1]), dtype=torch.float32)
        observed = torch.zeros((len(batch), max_len, batch[0][f"{prefix}_observed_mask"].shape[1]), dtype=torch.bool)
        # Maschera booleana: True sui giorni reali [0..lengths[i]-1], False sul padding.
        valid = torch.arange(max_len)[None, :] < lengths[:, None]
        for i, s in enumerate(batch):
            n = int(lengths[i])
            seq[i, :n] = torch.from_numpy(s[f"{prefix}_seq"])
            observed[i, :n] = torch.from_numpy(s[f"{prefix}_observed_mask"])
        result[f"{prefix}_seq"] = seq
        result[f"{prefix}_observed_mask"] = observed
        result[f"{prefix}_lengths"] = lengths
        result[f"{prefix}_valid_mask"] = valid

    # 2) Tensori a lunghezza fissa (vista compatta a 3 step, posizioni, ultimo clear-sky e target) impilati lungo dim 0.
    for key in ("hist_clear_steps", "future_step_features", "history_clear_positions",
                "future_target_positions", "last_clear_target_raw", "last_clear_target_norm",
                "target_norm", "target_raw", "target_valid"):
        result[key] = torch.from_numpy(np.stack([s[key] for s in batch]))

    # 3) Metadati scalari per finestra convertiti in tensori 1D (long per climate_idx, bool per i flag).
    result["climate_idx"] = torch.tensor([s["climate_idx"] for s in batch], dtype=torch.long)
    for key in ("is_spatial_val", "has_target"):
        result[key] = torch.tensor([s[key] for s in batch], dtype=torch.bool)
    return result


def create_dataloader(
    split: Union[str, Path, None] = None, batch_size: int = 128,
    num_workers: int = 0, data_dir: Union[str, Path, None] = None,
    scaler: ArcsinhScaler | None = None, *, seed: int = SEED, **dataset_kwargs: Any,
) -> DataLoader:
    """Shuffle solo sul fit. Percorsi esterni consentiti per inferenza custom."""
    # Helper diretto che costruisce GreenEarthNetDataset e lo avvolge in un DataLoader riproducibile.
    dataset = GreenEarthNetDataset(split=split, data_dir=data_dir, scaler=scaler, **dataset_kwargs)
    return DataLoader(dataset, batch_size=batch_size, shuffle=dataset.is_training,
                      num_workers=num_workers, persistent_workers=(num_workers > 0),
                      collate_fn=collate_greenearthnet, pin_memory=torch.cuda.is_available(),
                      generator=torch.Generator().manual_seed(seed))