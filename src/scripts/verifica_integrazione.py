import argparse
import gc
import time
from itertools import combinations

import numpy as np
import torch
from torch.utils.data import RandomSampler, SequentialSampler

from src.core.runtime import get_device, set_seed
from src.preprocessing.batch_validation import verify_batch
from src.preprocessing.contracts import make_loader
from src.preprocessing.dataset import GreenEarthNetDataset
from src.preprocessing.scaler import ArcsinhScaler
from src.protocol.experiment_manifest import check_partition, load_manifest, split_fixed_validation


def require(condition, message):
    """Solleva un errore se la condizione e' falsa."""
    if not condition:
        raise AssertionError(message)


def check_device(scaler):
    """Piccolo test numerico sul dispositivo disponibile."""
    device = get_device()
    x = torch.tensor([[[[.1, .2, .3], [.2, .3, .4], [.3, .4, .5]]]],
                     dtype=torch.float32, device=device)
    y = scaler.inverse_transform_target(scaler.transform_target(x, target_axis=-2), target_axis=-2)
    torch.testing.assert_close(y.cpu(), x.cpu(), atol=1e-6, rtol=1e-5)
    print(f"Round-trip scaler su {device}: OK", flush=True)


def main():
    """Verifica l'integrazione tra dataset, scaler e modelli."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scaler-path", required=True)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=2, help="Thread CPU per verifica dei batch")
    args = ap.parse_args()
    if args.batch_size <= 0 or args.threads <= 0:
        ap.error("batch-size e threads devono essere positivi")
    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    scaler = ArcsinhScaler.from_json(args.scaler_path)
    manifest = load_manifest()
    require(scaler.source == "fit_only", "Il test del rilascio richiede scaler fit-only.")
    require(scaler.provenance["fit_windows"] == manifest["partitions"]["fit"]["n_windows"]
            and scaler.provenance["fit_id_sha256"] == manifest["scaler_fit_id_sha256"],
            "Provenienza fit inattesa.")
    ids = {}
    total = 0
    for split, role in (("train", "fit"), ("train_val", "selection")):
        start = time.perf_counter()
        full = GreenEarthNetDataset(split, scaler=scaler, climate_dropout_prob=0, weather_dropout_prob=0)
        if role == "fit":
            check_partition(full, manifest, role)
            ds = full
        else:
            ds, reserved = split_fixed_validation(full, manifest)
            del reserved
        loader = make_loader(ds, args.batch_size, seed=args.seed, shuffle=role == "fit")
        expected_count = manifest["partitions"][role]["n_windows"]
        ids[role] = set(loader.dataset.sample_ids)
        require(len(ids[role]) == expected_count, f"{role}: numerosità o ID incoerenti")
        if split == "train":
            require(isinstance(loader.sampler, RandomSampler) and not loader.sampler.replacement,
                    "Fit: shuffle senza sostituzione richiesto")
        else:
            require(isinstance(loader.sampler, SequentialSampler), f"{split}: ordine non sequenziale")
        require(not loader.drop_last, f"{split}: ultimo batch scartato")
        count, batches, valid_targets, max_error = 0, 0, 0, 0.0
        for batch in loader:
            verify_batch(batch)
            b = batch["history_seq"].shape[0]
            require(batch["has_target"].all().item(), f"{split}: target assente nel benchmark etichettato")
            valid = batch["target_valid"].bool()
            raw = batch["target_raw"]
            recovered = scaler.inverse_transform_target(batch["target_norm"], target_axis=-1)
            torch.testing.assert_close(recovered[valid], raw[valid], rtol=2e-5, atol=2e-6)
            if valid.any():
                max_error = max(max_error, (recovered[valid] - raw[valid]).abs().max().item())
            count += b
            batches += 1
            valid_targets += valid.sum().item()
        require(count == expected_count, f"{split}: numero finestre iterate non coerente")
        total += count
        print(f"{split:12} | {count:6} finestre | {batches:4} batch | "
              f"target validi={valid_targets}/{count*9} | errore max inversa={max_error:.3e} | "
              f"ruolo={role} | OK | {time.perf_counter()-start:.2f}s", flush=True)
        del loader, ds, full, batch
        gc.collect()
    for a, b in combinations(ids, 2):
        require(not (ids[a] & ids[b]), f"ID in comune: {a}, {b}")
    print("ID disgiunti tra fit e selection: OK", flush=True)
    check_device(scaler)
    print(f"SUCCESSO: {total} finestre di fit e selection controllate in batch.", flush=True)


if __name__ == "__main__":
    main()
