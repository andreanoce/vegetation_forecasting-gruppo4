"""Partizioni interne riproducibili per A.5.1b; nessun accesso a ID/OOD."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
from torch.utils.data import Subset

from src.Eval.contracts import dataset_indices, dataset_provenance
from src.Prep.dataset import GreenEarthNetDataset

from Modelli.experiment_manifest import (recipe_manifest, verify_metadata_snapshot,
    split_fixed_validation, check_partition, SUBSET_SEED)

INTERNAL = ("train_val_s", "train_val_t")


def subset_positions(dataset, positions):
    return Subset(dataset, sorted(int(i) for i in positions))


def sample_subset(dataset, limit, seed):
    if limit < 0:
        raise ValueError("Limite negativo.")
    if limit and limit < len(dataset):
        ids = np.random.default_rng(seed).choice(len(dataset), limit, replace=False)
        return subset_positions(dataset, ids)
    return dataset


def area_set(dataset):
    root, ids = dataset_indices(dataset)
    return set(str(root.area[i]) for i in ids)


def reserve_calibration(dataset, fraction, seed, limit=0):
    """Separa intere aree PRIMA del subset di debug, senza usare valori dei target."""
    root, ids = dataset_indices(dataset)
    if root.split not in INTERNAL:
        raise ValueError("Calibration: solo validation interne.")
    if not math.isfinite(fraction) or not 0 < fraction <= .5:
        raise ValueError("Frazione calibration in (0, 0.5].")
    groups = sorted(area_set(dataset))
    if len(groups) < 2:
        raise ValueError(f"{root.split}: servono almeno due aree per separare selection/calibration.")
    rng = np.random.default_rng(seed)
    n = min(len(groups)-1, max(1, math.ceil(len(groups)*fraction)))
    reserved = set(rng.choice(groups, n, replace=False).tolist())
    selection = subset_positions(dataset, [p for p, i in enumerate(ids) if str(root.area[i]) not in reserved])
    calibration = subset_positions(dataset, [p for p, i in enumerate(ids) if str(root.area[i]) in reserved])
    selection = sample_subset(selection, limit, seed)
    calibration = sample_subset(calibration, limit, seed)
    if not len(selection) or not len(calibration) or area_set(selection) & area_set(calibration):
        raise ValueError("Partizioni di calibration non disgiunte o vuote.")
    return selection, calibration


def provenance_with_areas(dataset):
    return dict(dataset_provenance(dataset), areas=sorted(area_set(dataset)))


def reconstruct_validation(scaler, recipe, expected, reserved=None):
    """Ricostruisce le esatte selection e calibration usando seed, limite e hash."""
    seed = int(recipe["seed"])
    limit = int(recipe.get("limit", 0))
    val_limit = max(1, limit // 4) if limit else 0
    fraction = float(recipe.get("calibration_fraction", 0.0))
    manifest = recipe_manifest(recipe)
    if manifest is not None:
        verify_metadata_snapshot(manifest)
        seed = SUBSET_SEED
    if bool(fraction or manifest is not None) != (reserved is not None):
        raise ValueError("Ricetta e provenienza della calibration incoerenti.")
    if set(expected) != set(INTERNAL) or (reserved is not None and set(reserved) != set(INTERNAL)):
        raise ValueError("Partizioni interne del checkpoint incomplete.")
    selection, calibration = {}, {}
    for split in INTERNAL:
        ds = GreenEarthNetDataset(split=split, scaler=scaler, climate_dropout_prob=0, weather_dropout_prob=0)
        if manifest is not None or fraction:
            if manifest is not None:
                ds, cal = split_fixed_validation(ds, manifest)
                ds, cal = (sample_subset(x, val_limit, seed) for x in (ds, cal))
            else:
                ds, cal = reserve_calibration(ds, fraction, seed, val_limit)
            if provenance_with_areas(cal) != reserved[split]:
                raise ValueError(f"Calibration {split}: hash, aree o protocollo diversi dal checkpoint.")
            calibration[split] = cal
        else:
            ds = sample_subset(ds, val_limit, seed)
        if dataset_provenance(ds) != expected[split]:
            raise ValueError(f"Selection {split}: hash o protocollo diverso dal checkpoint.")
        selection[split] = ds
    return selection, calibration


def reconstruct_fit(scaler, ck):
    ds = GreenEarthNetDataset(split="train", scaler=scaler, climate_dropout_prob=0, weather_dropout_prob=0)
    manifest = recipe_manifest(ck["args"])
    seed = int(ck["args"]["seed"])
    if manifest is not None:
        verify_metadata_snapshot(manifest)
        check_partition(ds, manifest, "fit")
        seed = SUBSET_SEED
    ds = sample_subset(ds, int(ck["args"].get("limit", 0)), seed)
    if dataset_provenance(ds, fit=True) != ck["provenance"]["train"]:
        raise ValueError("Il fit ricostruito non coincide con il fit del checkpoint generale.")
    return ds


def climate_subset(dataset, climate, same=True):
    root, ids = dataset_indices(dataset)
    return subset_positions(dataset, [p for p, i in enumerate(ids) if (str(root.climate[i]) == climate) == same])


def eligible_climates(train, selection):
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
    specialized = sample_subset(climate_subset(train, climate), limit, seed)
    if not len(specialized):
        raise ValueError("Classe climatica senza finestre di fit.")
    general = sample_subset(train, len(specialized), seed + 1)
    if len(general) != len(specialized):
        raise ValueError("Budget di esposizione non uguale.")
    dataset_provenance(specialized, fit=True)
    dataset_provenance(general, fit=True)
    return specialized, general


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def require_general_checkpoint(ck):
    if ck.get("calibration") is not None or ck["provenance"].get("finetuning") is not None:
        raise ValueError("Serve un checkpoint generale non calibrato, non una variante derivata.")
