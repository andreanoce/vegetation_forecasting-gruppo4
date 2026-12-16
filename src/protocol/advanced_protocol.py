"""Partizioni interne riproducibili per A.5.1b; nessun accesso a ID/OOD."""

from __future__ import annotations
import math
import numpy as np
from torch.utils.data import Subset
from src.preprocessing.contracts import dataset_indices, dataset_provenance
from src.preprocessing.dataset import GreenEarthNetDataset
from src.core.artifacts import sha256 as file_sha256
from src.protocol.experiment_manifest import (recipe_manifest, verify_metadata_snapshot,
    split_fixed_validation, split_validation_partitions, check_partition, SUBSET_SEED)
from src.config import CALIBRATION_FRACTION_OF_VAL

# Unico split interno di validation ammesso dal protocollo (mai val_id, ood_s o ood_t).
INTERNAL = ("train_val",)

def subset_positions(dataset, positions):
    # Crea un Subset ordinando gli indici locali in modo crescente per mantenere ordine deterministico.
    return Subset(dataset, sorted(int(i) for i in positions))


def sample_subset(dataset, limit, seed):
    # Campiona senza reinserimento `limit` finestre in modo riproducibile; se limit è 0 o >= len(dataset) restituisce l'intero dataset.
    if limit < 0:
        raise ValueError("Limite negativo.")
    if limit and limit < len(dataset):
        ids = np.random.default_rng(seed).choice(len(dataset), limit, replace=False)
        return subset_positions(dataset, ids)
    return dataset


def area_set(dataset):
    # Estrae l'insieme dei codici area distinti presenti nel dataset o nel Subset fornito.
    root, ids = dataset_indices(dataset)
    return set(str(root.area[i]) for i in ids)


def reserve_calibration(dataset, fraction, seed, limit=0):
    """Selection/calibration della policy, prima del subset di debug.
    La divisione e' fissata dallo splitting, non dal seed: `fraction` deve coincidere con CALIBRATION_FRACTION_OF_VAL e serve solo a rendere esplicita la ricetta."""
    # Controlla che il dataset appartenga a una validation interna e che la frazione coincida con quella del protocollo.
    root, _ = dataset_indices(dataset)
    if root.split not in INTERNAL:
        raise ValueError("Calibration: solo validation interne.")
    if not math.isfinite(fraction) or fraction != CALIBRATION_FRACTION_OF_VAL:
        raise ValueError(f"Frazione calibration fissata dal protocollo: {CALIBRATION_FRACTION_OF_VAL}.")
    # Separa selection e calibration secondo le partizioni della SplitPolicy, poi applica l'eventuale limite di debug.
    selection, calibration = split_validation_partitions(dataset)
    selection = sample_subset(selection, limit, seed)
    calibration = sample_subset(calibration, limit, seed)
    if not len(selection) or not len(calibration):
        raise ValueError("Partizioni di calibration vuote.")
    return selection, calibration


def provenance_with_areas(dataset):
    # Arricchisce la provenienza standard del dataset (split, n_windows, ids_sha256, policy, scaler) con l'elenco ordinato delle aree.
    return dict(dataset_provenance(dataset), areas=sorted(area_set(dataset)))


def reconstruct_validation(scaler, recipe, expected, reserved=None):
    """Ricostruisce le esatte selection e calibration usando seed, limite e hash."""
    # Legge seed, limite di debug (su validation scalato a un quarto, minimo 1) e frazione di calibrazione dalla ricetta salvata.
    seed = int(recipe["seed"])
    limit = int(recipe.get("limit", 0))
    val_limit = max(1, limit // 4) if limit else 0
    fraction = float(recipe.get("calibration_fraction", 0.0))
    # Se il run fa riferimento a un manifest di campagna, verifica lo snapshot dei metadati e usa SUBSET_SEED fisso.
    manifest = recipe_manifest(recipe)
    if manifest is not None:
        verify_metadata_snapshot(manifest)
        seed = SUBSET_SEED
    # Blocca checkpoint privi di reservation canonica o con chiavi di partizione non conformi a INTERNAL.
    if reserved is None or (manifest is None and fraction != CALIBRATION_FRACTION_OF_VAL):
        raise ValueError("Checkpoint senza reservation canonica. Ricreare il run per usare la selection.")
    if set(expected) != set(INTERNAL) or set(reserved) != set(INTERNAL):
        raise ValueError("Partizioni interne del checkpoint incomplete.")

    selection, calibration = {}, {}
    for split in INTERNAL:
        # Carica la validation interna con dropout azzerato e ricostruisce le due partizioni tramite manifest o policy.
        ds = GreenEarthNetDataset(split=split, scaler=scaler, climate_dropout_prob=0, weather_dropout_prob=0)
        if manifest is not None:
            ds, cal = split_fixed_validation(ds, manifest)
            ds, cal = (sample_subset(x, val_limit, seed) for x in (ds, cal))
        else:
            ds, cal = reserve_calibration(ds, fraction, seed, val_limit)
        # Verifica crittografica che calibration e selection ricostruite coincidano esattamente con quelle registrate nel checkpoint.
        if provenance_with_areas(cal) != reserved[split]:
            raise ValueError(f"Calibration {split}: hash, aree o protocollo diversi dal checkpoint.")
        calibration[split] = cal
        if dataset_provenance(ds) != expected[split]:
            raise ValueError(f"Selection {split}: hash o protocollo diverso dal checkpoint.")
        selection[split] = ds
    return selection, calibration


def reconstruct_fit(scaler, ck):
    # Ricostruisce esattamente il dataset di training (`fit`) usato dal checkpoint generale `ck`, senza dropout stocastico.
    ds = GreenEarthNetDataset(split="train", scaler=scaler, climate_dropout_prob=0, weather_dropout_prob=0)
    manifest = recipe_manifest(ck["args"])
    seed = int(ck["args"]["seed"])
    # In presenza di manifest verifica integrità dei metadati e appartenenza esatta alla partizione `fit`.
    if manifest is not None:
        verify_metadata_snapshot(manifest)
        check_partition(ds, manifest, "fit")
        seed = SUBSET_SEED
    # Riapplica l'eventuale limite di debug e controlla che la provenienza coincida con il checkpoint.
    ds = sample_subset(ds, int(ck["args"].get("limit", 0)), seed)
    if dataset_provenance(ds, fit=True) != ck["provenance"]["train"]:
        raise ValueError("Il fit ricostruito non coincide con il fit del checkpoint generale.")
    return ds


def climate_subset(dataset, climate, same=True):
    # Filtra il dataset mantenendo le finestre della classe climatica `climate` (se same=True) oppure tutte le altre (se same=False).
    root, ids = dataset_indices(dataset)
    return subset_positions(dataset, [p for p, i in enumerate(ids) if (str(root.climate[i]) == climate) == same])


def eligible_climates(train, selection):
    # Individua le classi climatiche note presenti con almeno una finestra sia nel fit sia nella selection.
    root, ids = dataset_indices(train)
    classes = sorted(set(str(root.climate[i]) for i in ids) - {"unknown"})
    counts = {}
    for c in classes:
        nums = [len(climate_subset(train, c)), *(len(climate_subset(selection[s], c)) for s in INTERNAL)]
        if min(nums) > 0:
            counts[c] = nums
    return counts


def matched_training_sets(train, climate, limit, seed):
    """Stesso numero di finestre e stessa origine fit; controllo generale non esclude la classe."""
    # Estrae fino a `limit` finestre del clima target per lo specialista e campiona un controllo generale della stessa dimensione.
    specialized = sample_subset(climate_subset(train, climate), limit, seed)
    if not len(specialized):
        raise ValueError("Classe climatica senza finestre di fit.")
    general = sample_subset(train, len(specialized), seed + 1)
    if len(general) != len(specialized):
        raise ValueError("Budget di esposizione non uguale.")
    # Garantisce che entrambi i sottoinsiemi provengano esclusivamente dalla partizione fit del train ufficiale.
    dataset_provenance(specialized, fit=True)
    dataset_provenance(general, fit=True)
    return specialized, general


def require_general_checkpoint(ck):
    # Impedisce di calibrare o rifinire nuovamente un checkpoint già calibrato o già sottoposto a fine-tuning.
    if ck.get("calibration") is not None or ck["provenance"].get("finetuning") is not None:
        raise ValueError("Serve un checkpoint generale non calibrato, non una variante derivata.")