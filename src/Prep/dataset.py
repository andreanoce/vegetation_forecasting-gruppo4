"""Dataset e DataLoader PyTorch per il preprocessing comune."""

import hashlib
import warnings
from pathlib import Path
from typing import Any, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.config import (
    SEED, FEATURE_NAMES, WEATHER_COLS, TRAIN_CUTOFF_DATE, VAL_START_DATE,
    SPATIAL_VAL_AREAS, CLIMATE_DROPOUT_PROB, WEATHER_DROPOUT_PROB,
    TRAIN_FAMILY_SPLITS, SPLIT_SUBFOLDER_NAMES, resolve_dataset_folder,
)
from src.Prep.preprocessing import apply_weather_sensor_dropout, preprocess_window
from src.Prep.raw_data import RawArea, RawWindow, find_npz_files
from src.Prep.scaler import ArcsinhScaler
from src.Prep.splitting import PARTITIONS_BY_SPLIT, SplitPolicy, _to_iso_date

# Alias mantenuto per gli script diagnostici precedenti.
_find_npz_files = find_npz_files


class GreenEarthNetDataset(Dataset):
    """Carica solo le finestre richieste; preprocessing lazy e cache opzionale.

    Passare sempre lo stesso scaler del training, anche in validation.
    Gli split interni provengono esclusivamente dal train ufficiale. Per
    inferenza su una cartella/file esterno usare data_dir (split='custom').
    I dati senza target sono ammessi solo in modalita' custom.
    """

    def __init__(
        self, split: Union[str, Path, None] = None,
        data_dir: Union[str, Path, None] = None,
        scaler: ArcsinhScaler | None = None,
        train_cutoff_date: str = TRAIN_CUTOFF_DATE,
        val_start_date: str = VAL_START_DATE,
        spatial_val_areas: set[str] | None = None,
        climate_dropout_prob: float = CLIMATE_DROPOUT_PROB,
        weather_dropout_prob: float = WEATHER_DROPOUT_PROB,
        cache_in_ram: bool | None = None,
    ):
        super().__init__()
        self.split = ("custom" if data_dir is not None else "train") if split is None else str(split)
        self.is_training = self.split == "train"
        is_train_family = self.split in TRAIN_FAMILY_SPLITS
        self.policy = SplitPolicy(train_cutoff_date, val_start_date,
                                  frozenset(SPATIAL_VAL_AREAS if spatial_val_areas is None else spatial_val_areas))
        # Una sola istanza coerente tra fit, validation e inferenza.
        # ArcsinhScaler() resta disponibile come scelta esplicita dello scaler ufficiale.
        if scaler is None:
            raise ValueError("Specificare lo scaler del training: official o fit_only. "
                             "Non viene scelto implicitamente uno scaler per il Dataset.")
        self.scaler = scaler
        if is_train_family:
            self.scaler.validate_for_policy(self.policy)
        for name, value in (("climate_dropout_prob", climate_dropout_prob),
                            ("weather_dropout_prob", weather_dropout_prob)):
            if not 0 <= value <= 1:
                raise ValueError(f"{name} deve appartenere a [0, 1].")
        self.climate_dropout_prob = climate_dropout_prob if self.is_training else 0.0
        self.weather_dropout_prob = weather_dropout_prob if self.is_training else 0.0
        self.cache_in_ram = False if cache_in_ram is None else bool(cache_in_ram)
        self._cache: dict[int, dict[str, Any]] = {}
        self.feature_names = list(FEATURE_NAMES)
        folder = resolve_dataset_folder(self.split, data_dir)
        paths = find_npz_files(folder, trusted_root=folder if is_train_family else None)
        if is_train_family and (missing := self.policy.spatial_val_areas - {p.name for p in paths}):
            raise ValueError(f"Aree riservate mancanti nel train: {sorted(missing)}")
        self._windows: list[RawWindow] = []
        self.sample_ids: list[str] = []
        self.is_spatial_val: list[bool] = []
        self.semantic_keys: list[tuple | None] = []
        self.partitions: list[str] = []
        seen_keys = set()
        self.semantic_collisions = 0
        for path in paths:
            # Un'intera area non puo' appartenere simultaneamente a fit e val_s.
            is_spatial = is_train_family and path.name in self.policy.spatial_val_areas
            if is_train_family:
                if self.split in ("train", "train_val_t") and is_spatial:
                    continue
                if self.split == "train_val_s" and not is_spatial:
                    continue
            area = RawArea(path, folder, strict=self.split in SPLIT_SUBFOLDER_NAMES)
            for i in range(len(area)):
                partition = area.partition(i, self.policy) if is_train_family else self.split
                if is_train_family and partition not in PARTITIONS_BY_SPLIT[self.split]:
                    continue
                w = area.window(i)
                if w.semantic_key is not None:
                    if w.semantic_key in seen_keys:
                        self.semantic_collisions += 1
                        if is_train_family:
                            raise ValueError(f"Chiave semantica ripetuta nel train interno: {w.sample_id}")
                    seen_keys.add(w.semantic_key)
                self._windows.append(w)
                self.sample_ids.append(w.sample_id)
                self.semantic_keys.append(w.semantic_key)
                self.is_spatial_val.append(bool(is_spatial))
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
        if self.is_training and self.scaler.source == "fit_only":
            fp = hashlib.sha256()
            for sample_id in self.sample_ids:
                fp.update(f"{sample_id.split('/', 1)[1]}:fit\n".encode("utf-8"))
            provenance = self.scaler.provenance
            if provenance["fit_windows"] != len(self._windows) or provenance["fit_id_sha256"] != fp.hexdigest():
                raise ValueError("Lo scaler fit-only non corrisponde agli ID del fit corrente.")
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
        item = base
        if self.climate_dropout_prob > 0 and torch.rand(()).item() < self.climate_dropout_prob:
            item = dict(item)
            item["climate_idx"] = np.int64(0)
        if self.weather_dropout_prob > 0:
            mask = (torch.rand(len(WEATHER_COLS)) < self.weather_dropout_prob).numpy()
            item = apply_weather_sensor_dropout(item, mask)
        return item


def collate_greenearthnet(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Padding a destra; True nelle valid_mask = giorno reale, observed = osservato."""
    if not batch:
        raise ValueError("Batch vuoto.")
    result = {}
    for prefix in ("history", "future"):
        lengths = torch.tensor([len(s[f"{prefix}_seq"]) for s in batch], dtype=torch.long)
        max_len = int(lengths.max())
        seq = torch.zeros((len(batch), max_len, batch[0][f"{prefix}_seq"].shape[1]), dtype=torch.float32)
        observed = torch.zeros((len(batch), max_len, batch[0][f"{prefix}_observed_mask"].shape[1]), dtype=torch.bool)
        valid = torch.arange(max_len)[None, :] < lengths[:, None]
        for i, s in enumerate(batch):
            n = int(lengths[i])
            seq[i, :n] = torch.from_numpy(s[f"{prefix}_seq"])
            observed[i, :n] = torch.from_numpy(s[f"{prefix}_observed_mask"])
        result[f"{prefix}_seq"] = seq
        result[f"{prefix}_observed_mask"] = observed
        result[f"{prefix}_lengths"] = lengths
        result[f"{prefix}_valid_mask"] = valid
    for key in ("hist_clear_steps", "future_step_features", "history_clear_positions",
                "future_target_positions", "last_clear_target_norm", "last_clear_target_raw",
                "target_norm", "target_raw", "target_valid"):
        result[key] = torch.from_numpy(np.stack([s[key] for s in batch]))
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
    dataset = GreenEarthNetDataset(split=split, data_dir=data_dir, scaler=scaler, **dataset_kwargs)
    return DataLoader(dataset, batch_size=batch_size, shuffle=dataset.is_training,
                      num_workers=num_workers, persistent_workers=(num_workers > 0),
                      collate_fn=collate_greenearthnet, pin_memory=torch.cuda.is_available(),
                      generator=torch.Generator().manual_seed(seed))
