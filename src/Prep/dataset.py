from pathlib import Path
from typing import Any, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.config import (
    SEED,
    WEATHER_COLS,
    resolve_dataset_folder,
)
from src.Prep.preprocessing import apply_weather_sensor_dropout, preprocess_window
from src.Prep.scaler import ArcsinhScaler

# 8 aree stratificate per clima riservate alla validazione spaziale (coprono BSk, Csa, Csb, Cfa, Cfb, Dfb, Dfc, unknown
# senza svuotare nessuna classe rara come Dfa dal training set)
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


def _to_iso_date(val: Any) -> str:
    """Estrae 'YYYY-MM-DD' da stringhe, numpy.str_, bytes o datetime64."""
    if isinstance(val, (bytes, np.bytes_)):
        return val.decode("utf-8")[:10]
    return str(val)[:10]


def _find_npz_files(folder: Path) -> list[Path]:
    """
    Trova tutti i file .npz in 'folder'.
    Se 'folder' contiene una sola sottocartella con i .npz (es. zip estratto), scende in quella.
    Se invece contiene più sottocartelle diverse coi .npz (es. è stata passata per errore la
    cartella padre DATA/ con tutti e 4 gli split), solleva ValueError per evitare di mescolarli.
    """
    if folder.is_file() and folder.suffix == ".npz":
        return [folder]
    direct = sorted(folder.glob("*.npz"))
    if direct:
        return direct

    recursive = sorted(folder.rglob("*.npz"))
    parent_dirs = {p.parent for p in recursive}
    if len(parent_dirs) > 1:
        dir_names = [d.name for d in sorted(parent_dirs)]
        raise ValueError(
            f"Trovati file .npz in più sottocartelle diverse dentro '{folder}': {dir_names}. "
            "Specifica il percorso di un singolo split."
        )
    return recursive


class GreenEarthNetDataset(Dataset):
    """
    Dataset PyTorch per GreenEarthNet (previsione multi-output di NDVI, GNDVI, EVI).
    Accetta sia i nomi degli split ('train', 'train_val', 'train_val_s', 'train_val_t',
    'val_id', 'ood_s', 'ood_t'), sia QUALSIASI percorso/cartella esterna (tramite 'data_dir'
    o direttamente in 'split') per valutare sull'Hidden Test Split fornito all'esame.
    """

    def __init__(
        self,
        split: Union[str, Path, None] = None,
        data_dir: Union[str, Path, None] = None,
        scaler: ArcsinhScaler | None = None,
        train_cutoff_date: str = "2019-07-01",
        val_start_date: str = "2019-07-08",
        spatial_val_areas: set[str] | None = None,
        climate_dropout_prob: float = 0.25,
        weather_dropout_prob: float = 0.0,
        cache_in_ram: bool | None = None,
    ):
        super().__init__()
        if split is None:
            split_str = "custom" if data_dir is not None else "train"
        else:
            split_str = str(split)

        self.split = split_str
        self.scaler = scaler if scaler is not None else ArcsinhScaler()

        is_train_family = split_str in ("train", "train_val", "train_val_s", "train_val_t")
        self.is_training = split_str == "train"
        self.climate_dropout_prob = climate_dropout_prob if self.is_training else 0.0
        self.weather_dropout_prob = weather_dropout_prob if self.is_training else 0.0

        self.cache_in_ram = is_train_family if cache_in_ram is None else cache_in_ram
        self._cache: dict[int, dict[str, Any]] = {}
        held_out_areas = SPATIAL_VAL_AREAS if spatial_val_areas is None else spatial_val_areas

        folder = resolve_dataset_folder(split=split_str, data_dir=data_dir)
        if not folder.exists():
            raise FileNotFoundError(f"La cartella dati non esiste: {folder}")

        npz_files = _find_npz_files(folder)
        if not npz_files:
            raise FileNotFoundError(f"Nessun file .npz trovato in: {folder}")

        self.histories: list[np.ndarray] = []
        self.futures: list[np.ndarray] = []
        self.targets: list[np.ndarray] = []
        self.target_masks: list[np.ndarray] = []
        self.ftps: list[np.ndarray] = []
        self.climates: list[str] = []
        self.is_spatial_val: list[bool] = []

        for npz_path in npz_files:
            is_spatial_area = is_train_family and (npz_path.name in held_out_areas)

            if is_train_family:
                if split_str == "train" and is_spatial_area:
                    continue
                if split_str == "train_val_s" and not is_spatial_area:
                    continue
                if split_str == "train_val_t" and is_spatial_area:
                    continue

            with np.load(npz_path, allow_pickle=True) as z:
                n_total = len(z["target"])

                if is_train_family and split_str == "train":
                    tts = z["target_timestamps"]
                    indices = [
                        i for i in range(n_total)
                        if _to_iso_date(tts[i][-1]) < train_cutoff_date
                    ]
                elif is_train_family and (
                    split_str == "train_val_s" or (split_str == "train_val" and is_spatial_area)
                ):
                    indices = list(range(n_total))
                elif is_train_family and split_str in ("train_val", "train_val_t") and not is_spatial_area:
                    hts = z["history_timestamps"]
                    indices = [
                        i for i in range(n_total)
                        if _to_iso_date(hts[i][0]) >= val_start_date
                    ]
                else:
                    indices = list(range(n_total))

                if not indices:
                    continue

                hist_arr = z["history"]
                fut_arr = z["future"]
                targ_arr = z["target"]
                tmask_arr = (
                    z["target_mask"]
                    if "target_mask" in z.files
                    else np.zeros_like(targ_arr, dtype=bool)
                )
                ftp_arr = z["future_target_positions"]
                clim_arr = (
                    z["climate"]
                    if "climate" in z.files
                    else np.full(n_total, "unknown", dtype=object)
                )

                for i in indices:
                    self.histories.append(hist_arr[i])
                    self.futures.append(fut_arr[i])
                    self.targets.append(targ_arr[i])
                    self.target_masks.append(tmask_arr[i])
                    self.ftps.append(ftp_arr[i])
                    self.climates.append(str(clim_arr[i]))
                    self.is_spatial_val.append(bool(is_spatial_area))

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if self.cache_in_ram and idx in self._cache:
            base_item = self._cache[idx]
        else:
            base_item = preprocess_window(
                history=self.histories[idx],
                future=self.futures[idx],
                target=self.targets[idx],
                future_target_positions=self.ftps[idx],
                climate=self.climates[idx],
                scaler=self.scaler,
                target_mask=self.target_masks[idx],
            )
            base_item["is_spatial_val"] = self.is_spatial_val[idx]
            if self.cache_in_ram:
                self._cache[idx] = base_item

        item = base_item
        if self.climate_dropout_prob > 0.0 and torch.rand(1).item() < self.climate_dropout_prob:
            item = dict(item)
            item["climate_idx"] = np.int64(0)

        if self.weather_dropout_prob > 0.0:
            drop_mask = (torch.rand(len(WEATHER_COLS)) < self.weather_dropout_prob).numpy()
            if drop_mask.any():
                item = apply_weather_sensor_dropout(item, drop_mask)

        return item


def collate_greenearthnet(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """
    Unisce una lista di campioni di lunghezza variabile in un batch PyTorch,
    applicando zero-padding a history_seq e future_seq e creando le maschere booleane.
    """
    batch_size = len(batch)
    h_lens = [sample["history_seq"].shape[0] for sample in batch]
    f_lens = [sample["future_seq"].shape[0] for sample in batch]

    max_h = max(h_lens)
    max_f = max(f_lens)
    h_dim = batch[0]["history_seq"].shape[1]
    f_dim = batch[0]["future_seq"].shape[1]

    history_padded = torch.zeros((batch_size, max_h, h_dim), dtype=torch.float32)
    future_padded = torch.zeros((batch_size, max_f, f_dim), dtype=torch.float32)

    history_valid_mask = torch.zeros((batch_size, max_h), dtype=torch.bool)
    future_valid_mask = torch.zeros((batch_size, max_f), dtype=torch.bool)

    for i, sample in enumerate(batch):
        hl = h_lens[i]
        fl = f_lens[i]
        history_padded[i, :hl] = torch.from_numpy(sample["history_seq"])
        future_padded[i, :fl] = torch.from_numpy(sample["future_seq"])
        history_valid_mask[i, :hl] = True
        future_valid_mask[i, :fl] = True

    return {
        "history_seq": history_padded,                                                             # (B, max_H, 31)
        "history_lengths": torch.tensor(h_lens, dtype=torch.long),                                 # (B,)
        "history_valid_mask": history_valid_mask,                                                  # (B, max_H)
        "future_seq": future_padded,                                                               # (B, max_F, 28)
        "future_lengths": torch.tensor(f_lens, dtype=torch.long),                                  # (B,)
        "future_valid_mask": future_valid_mask,                                                    # (B, max_F)
        "hist_clear_steps": torch.from_numpy(np.stack([s["hist_clear_steps"] for s in batch])),    # (B, 3, 30)
        "future_step_features": torch.from_numpy(np.stack([s["future_step_features"] for s in batch])),  # (B, 3, 35)
        "future_target_positions": torch.from_numpy(np.stack([s["future_target_positions"] for s in batch])),  # (B, 3)
        "last_clear_target_norm": torch.from_numpy(np.stack([s["last_clear_target_norm"] for s in batch])),    # (B, 3)
        "last_clear_target_raw": torch.from_numpy(np.stack([s["last_clear_target_raw"] for s in batch])),      # (B, 3)
        "climate_idx": torch.tensor([s["climate_idx"] for s in batch], dtype=torch.long),          # (B,)
        "is_spatial_val": torch.tensor([s["is_spatial_val"] for s in batch], dtype=torch.bool),    # (B,)
        "target_norm": torch.from_numpy(np.stack([s["target_norm"] for s in batch])),              # (B, 3, 3)
        "target_raw": torch.from_numpy(np.stack([s["target_raw"] for s in batch])),                # (B, 3, 3)
        "target_valid": torch.from_numpy(np.stack([s["target_valid"] for s in batch])),            # (B, 3, 3)
    }


def create_dataloader(
    split: Union[str, Path, None] = None,
    batch_size: int = 128,
    num_workers: int = 0,
    data_dir: Union[str, Path, None] = None,
    scaler: ArcsinhScaler | None = None,
    **dataset_kwargs: Any,
) -> DataLoader:
    """
    Crea il DataLoader pronto per il training o la valutazione.
    Casi supportati:
      - create_dataloader() o create_dataloader("train") -> training con split spazio-temporale e shuffle
      - create_dataloader("train", data_dir="/custom/path") -> training da percorso custom con tutti i filtri
      - create_dataloader(data_dir="/exam/hidden_split") o create_dataloader("/exam/hidden_split")
        -> test set custom completo senza filtri né shuffle
    """
    resolved_split = ("custom" if data_dir is not None else "train") if split is None else str(split)
    dataset = GreenEarthNetDataset(
        split=resolved_split,
        data_dir=data_dir,
        scaler=scaler,
        **dataset_kwargs,
    )
    shuffle = resolved_split == "train"
    generator = torch.Generator().manual_seed(SEED) if shuffle else None

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        persistent_workers=(num_workers > 0),
        collate_fn=collate_greenearthnet,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )