"""Verifica tutti i batch del benchmark distribuito, senza training o tuning.

Usare lo scaler fit-only gia' salvato. I conteggi attesi si riferiscono allo
snapshot consegnato ai docenti e alla configurazione v0.1.0, non all'Hidden Test.
"""

import argparse
import gc
import time
from itertools import combinations

import numpy as np
import torch
from torch.utils.data import RandomSampler, SequentialSampler

from scripts.orchestrator import get_device, set_seed, verify_batch
from src.Prep.dataset import create_dataloader
from src.Prep.scaler import ArcsinhScaler

EXPECTED = {
    "train": (81476, 0), "train_val_s": (4209, 0), "train_val_t": (12504, 0),
    "val_id": (3336, 357), "ood_s": (25576, 2618), "ood_t": (6511, 645),
}
FIT_HASH = "a42b45ceea9f9b8f584f59926e42d0cdd6e50f8c3eb67b2d22d99c99b636c320"


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def check_device(scaler):
    """Smoke test aritmetico sul backend disponibile, non benchmark di training."""
    device = get_device()
    x = torch.tensor([[[[.1, .2, .3], [.2, .3, .4], [.3, .4, .5]]]],
                     dtype=torch.float32, device=device)
    y = scaler.inverse_transform_target(scaler.transform_target(x, target_axis=-2), target_axis=-2)
    torch.testing.assert_close(y.cpu(), x.cpu(), atol=1e-6, rtol=1e-5)
    print(f"Round-trip scaler su {device}: OK", flush=True)


def main():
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
    require(scaler.source == "fit_only", "Il test del rilascio richiede scaler fit-only.")
    require(scaler.provenance["fit_windows"] == EXPECTED["train"][0]
            and scaler.provenance["fit_id_sha256"] == FIT_HASH, "Provenienza fit inattesa.")
    ids, areas = {}, {}
    total = 0
    for split, (expected_count, expected_collisions) in EXPECTED.items():
        start = time.perf_counter()
        loader = create_dataloader(split, scaler=scaler, batch_size=args.batch_size,
                                   num_workers=0, seed=args.seed, cache_in_ram=False)
        ds = loader.dataset
        require(len(ds) == expected_count, f"{split}: numerosita' inattesa")
        require(ds.semantic_collisions == expected_collisions, f"{split}: collisioni inattese")
        ids[split] = set(ds.sample_ids)
        areas[split] = set(ds.area.tolist())
        require(len(ids[split]) == expected_count, f"{split}: ID duplicati")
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
              f"collisioni={ds.semantic_collisions} | OK | {time.perf_counter()-start:.2f}s", flush=True)
        del loader, ds, batch
        gc.collect()
    for a, b in combinations(ids, 2):
        require(not (ids[a] & ids[b]), f"ID in comune: {a}, {b}")
    require(not (areas["train"] & areas["train_val_s"]), "Aree fit/val_s sovrapposte")
    combined = create_dataloader("train_val", scaler=scaler, batch_size=args.batch_size,
                                 num_workers=0, cache_in_ram=False, seed=args.seed).dataset
    require(len(combined) == 16713 and set(combined.sample_ids) == ids["train_val_s"] | ids["train_val_t"],
            "Validation combinata diversa dall'unione delle partizioni interne")
    print("Validation combinata: 16713, unione esatta | ID disgiunti: OK", flush=True)
    require(total == 133612, "Totale finestre trasformate inatteso")
    check_device(scaler)
    print(f"SUCCESSO: {total} finestre trasformate e controllate in batch; nessun fit su evaluation.", flush=True)


if __name__ == "__main__":
    main()
