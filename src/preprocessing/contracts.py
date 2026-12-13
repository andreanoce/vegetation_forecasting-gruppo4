"""Confine tra dati, modello e supervisione; unico per training e inferenza."""
from __future__ import annotations
import hashlib
import numpy as np
import torch
from torch.utils.data import Dataset, Subset, DataLoader
from src.config import FEATURE_NAMES, TARGET_NAMES, QUANTILES, FORECAST_CLEAR_SKY_STEPS

# I metadati della partizione e i target non entrano mai nel forward.
MODEL_INPUT_KEYS = frozenset({
    "history_seq", "future_seq", "history_observed_mask", "future_observed_mask",
    "history_valid_mask", "future_valid_mask", "history_lengths", "future_lengths",
    "hist_clear_steps", "future_step_features", "history_clear_positions",
    "future_target_positions", "last_clear_target_raw", "last_clear_target_norm", "climate_idx",
})

def model_inputs(batch, device=None):
    """Allowlist esplicita, anche per futuri campi del Data Contract."""
    # Filtra il batch tenendo solo le chiavi in MODEL_INPUT_KEYS e sposta i tensori su `device` se richiesto.
    return {k: (v.to(device) if device is not None else v)
            for k, v in batch.items() if k in MODEL_INPUT_KEYS}


def adapt_daily_batch(batch):
    """Vista giornaliera di Gabriele: 21 canali storici, solo 18 futuri."""
    # Estrae sequenze giornaliere, maschere di osservazione per canale e maschere di validità temporale.
    h, f = batch["history_seq"], batch["future_seq"]
    hm, fm = batch["history_observed_mask"], batch["future_observed_mask"]
    hv, fv = batch["history_valid_mask"], batch["future_valid_mask"]
    # Verifica che le sequenze abbiano la forma del Data Contract (31 canali history, 28 canali future).
    if h.ndim != 3 or h.shape[-1] != 31 or f.ndim != 3 or f.shape[-1] != 28:
        raise ValueError("Shape daily non conforme al Data Contract.")
    # Verifica dtype booleano e coerenza delle dimensioni delle maschere rispetto alle sequenze.
    for mask, shape in ((hm, (*h.shape[:2], 21)), (fm, (*f.shape[:2], 18)),
                        (hv, h.shape[:2]), (fv, f.shape[:2])):
        if mask.dtype != torch.bool or tuple(mask.shape) != tuple(shape):
            raise ValueError("Shape o dtype delle maschere daily non valido.")
    # Restituisce il dizionario compatto per le architetture giornaliere:
    # - taglia history ai primi 21 canali e future ai primi 18 (escludendo i canali derivati di missingness/flag).
    # - converte le maschere di osservazione al dtype float della sequenza.
    # - inverte `valid_mask` in `padding` (True = giorno di padding, convenzione PyTorch/Transformer).
    return {"history": h[..., :21], "future": f[..., :18],
            "history_observed": hm.to(h.dtype), "future_observed": fm.to(f.dtype),
            "history_padding": ~hv, "future_padding": ~fv,
            "target_positions": batch["future_target_positions"],
            "last_clear_target_norm": batch["last_clear_target_norm"]}


def supervised_mask(batch, *, key="target_norm"):
    """I placeholder numerici sono supervisionati soltanto se la maschera lo consente."""
    # Verifica presenza dei tre campi obbligatori per calcolare loss o metriche supervisionate.
    for name in (key, "target_valid", "has_target"):
        if name not in batch:
            raise ValueError(f"Supervisione: campo obbligatorio assente: {name}")
    y, mask, has = batch[key], batch["target_valid"], batch["has_target"]
    # Controlla forma dei target (B, 3 step, 3 indici) e coerenza di maschera e flag `has_target`.
    if y.ndim != 3 or y.shape[1:] != (FORECAST_CLEAR_SKY_STEPS, len(TARGET_NAMES)):
        raise ValueError(f"Shape target non conforme: {tuple(y.shape)}")
    if mask.shape != y.shape or has.shape != (y.shape[0],) or has.dtype != torch.bool:
        raise ValueError("Shape/dtype dei campi di supervisione non valido.")
    if not ((mask == 0) | (mask == 1)).all():
        raise ValueError("target_valid deve essere binaria.")
    valid = mask.bool()
    # Blocca esplicitamente training/valutazione se il batch contiene finestre prive di etichette.
    if not has.all():
        raise ValueError("Finestre senza etichette: usare la modalita' predict, non evaluation/training.")
    # Garantisce che nessun target marcato come valido contenga NaN o Inf.
    if not torch.isfinite(y[valid]).all():
        raise ValueError("Target dichiarato valido ma non finito.")
    return valid


def validate_output(pred, batch_size, *, quantiles=QUANTILES):
    """Controlli indipendenti dalle etichette, anche per Hidden Test."""
    # Verifica forma (B, 3 step, 3 indici, Q quantili), assenza di NaN/Inf e monotonicità dei quantili (q10 <= q50 <= q90).
    shape = (batch_size, FORECAST_CLEAR_SKY_STEPS, len(TARGET_NAMES), len(quantiles))
    if tuple(pred.shape) != shape:
        raise ValueError(f"Predizioni: shape {tuple(pred.shape)}, attesa {shape}.")
    if not torch.isfinite(pred).all():
        raise ValueError("Predizioni NaN/Inf: interrompere e diagnosticare il modello.")
    crossed = (pred[..., :-1] > pred[..., 1:]).any(dim=-1)
    if crossed.any():
        raise ValueError(f"Quantile crossing in {int(crossed.sum().item())} predizioni.")


def prediction_diagnostics(pred):
    """Diagnostiche su tutti gli output, senza usare i target."""
    # Calcola statistiche label-free (tasso di finitezza, tasso di quantile crossing e MPIW medio sugli output validi).
    p = np.asarray(pred, dtype=np.float64)
    finite = np.isfinite(p).all(axis=-1)
    crossed = (p[..., :-1] > p[..., 1:]).any(axis=-1)
    ordered = finite & ~crossed
    return {"n_predictions": int(finite.size), "n_finite_predictions": int(finite.sum()),
            "finiteness_rate": float(finite.mean()) if finite.size else None,
            "quantile_crossing_rate": float(crossed[finite].mean()) if finite.any() else None,
            "mpiw": float((p[..., -1] - p[..., 0])[ordered].mean()) if ordered.any() else None}


def dataset_indices(dataset):
    """Risolvi Subset e wrapper espliciti fino al Dataset comune."""
    # Import locale per evitare cicli di importazione tra contracts.py e dataset.py.
    from src.preprocessing.dataset import GreenEarthNetDataset
    # Srotola ricorsivamente eventuali wrapper IndexedDataset e Subset fino al dataset radice.
    if isinstance(dataset, IndexedDataset):
        return dataset_indices(dataset.dataset)
    if isinstance(dataset, Subset):
        root, ids = dataset_indices(dataset.dataset)
        return root, [ids[int(i)] for i in dataset.indices]
    if not isinstance(dataset, GreenEarthNetDataset):
        raise TypeError("Atteso GreenEarthNetDataset (eventualmente Subset/IndexedDataset).")
    return dataset, list(range(len(dataset)))


def dataset_provenance(dataset, *, fit=False):
    # Ricostruisce la provenienza tracciabile del dataset (split, numerosità, SHA-256 degli ID, policy e scaler)
    root, ids = dataset_indices(dataset)
    if not ids:
        raise ValueError("Dataset vuoto.")
    # Se richiesto per il training (fit=True), impone che ogni finestra appartenga alla partizione 'fit' del train ufficiale.
    if fit and (root.split != "train" or any(root.partitions[i] != "fit" for i in ids)):
        raise ValueError("Il fit usa esclusivamente le finestre della partizione fit del train ufficiale.")
    sample_ids = [root.sample_ids[i] for i in ids]
    # Impedisce finestre duplicate nello stesso subset/loader.
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("ID di finestra duplicati nel dataset selezionato.")
    # Calcola l'impronta SHA-256 ordinata degli ID delle finestre selezionate.
    digest = hashlib.sha256()
    for sample_id in sample_ids:
        digest.update((sample_id + "\n").encode("utf-8"))
    return {"split": root.split, "n_windows": len(ids), "ids_sha256": digest.hexdigest(),
            "split_policy": root.policy.to_dict(), "scaler_source": root.scaler.source}


def require_fit_loader(loader):
    # Guardia per le routine di training: verifica che il DataLoader punti esclusivamente alla partizione fit.
    if not hasattr(loader, "dataset"):
        raise TypeError("Il fit richiede un DataLoader del preprocessing comune.")
    return dataset_provenance(loader.dataset, fit=True)


class IndexedDataset(Dataset):
    """Aggiunge ID e area alla copia del campione, non alla cache del preprocessing.

    Sono metadati: restano fuori da MODEL_INPUT_KEYS e non entrano mai nel forward.
    Area e periodo servono solo a escludere i falsi negativi della loss contrastiva
    (finestre della stessa area con periodi sovrapposti).
    """
    def __init__(self, dataset):
        self.dataset = dataset
        root, ids = dataset_indices(dataset)
        # Pre-estrae sample_id, area e intervallo temporale (inizio history, fine future) per ogni indice del subset.
        self.sample_ids = [root.sample_ids[i] for i in ids]
        area = getattr(root, "area", None)  # assente solo in Dataset sintetici dei test
        self.areas = [str(area[i]) for i in ids] if area is not None else [None] * len(ids)
        windows = getattr(root, "_windows", None)
        # Periodo coperto (primo giorno di history, ultimo del future) in giorni dal 1970.
        self.periods = ([(_day(windows[i].history_dates[0]), _day(windows[i].future_dates[-1])) for i in ids]
                        if windows is not None else [None] * len(ids))

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, i):
        # Restituisce una copia del dizionario campione arricchita con i soli metadati non-model.
        return dict(self.dataset[i], sample_id=self.sample_ids[i], area=self.areas[i], period=self.periods[i])


def collate_indexed(samples):
    # Separa i metadati aggiuntivi, applica il collate standard del progetto e poi li riaggiunge al batch risultante.
    from src.preprocessing.dataset import collate_greenearthnet
    meta = ("sample_id", "area", "period")
    batch = collate_greenearthnet([{k: v for k, v in s.items() if k not in meta} for s in samples])
    batch["sample_ids"] = [s["sample_id"] for s in samples]
    areas = [s["area"] for s in samples]
    batch["areas"] = areas if all(a is not None for a in areas) else None
    periods = [s["period"] for s in samples]
    batch["periods"] = (torch.tensor(periods, dtype=torch.long) if all(p is not None for p in periods)
                        else None)
    return batch


def _day(value):
    """Data (stringa ISO o datetime64) -> giorni dal 1970-01-01."""
    # Estrae i primi 10 caratteri e li converte in intero di giorni dall'epoca Unix.
    return int(np.datetime64(str(value)[:10], "D").astype(np.int64))


def make_loader(dataset, batch_size, *, shuffle=False, seed=42, num_workers=0):
    # Lo shuffling è consentito esclusivamente sulla partizione fit del train ufficiale.
    if shuffle:
        dataset_provenance(dataset, fit=True)
    # Restituisce un DataLoader riproducibile (seed fissato sul Generator) con metadati di tracciamento allegati.
    return DataLoader(IndexedDataset(dataset), batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, collate_fn=collate_indexed,
                      generator=torch.Generator().manual_seed(seed))