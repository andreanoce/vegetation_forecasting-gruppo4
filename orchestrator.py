"""Orchestratore del preprocessing comune (training/evaluation ancora da integrare)."""

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch

from src.config import DATA_DIR, SEED, DEFAULT_SCALER_MODE, TRAIN_FAMILY_SPLITS, SPLIT_SUBFOLDER_NAMES
from src.Prep.dataset import create_dataloader
from src.Prep.preprocessing import FUTURE_SEQ_DIM, FUTURE_STEP_DIM, HIST_STEP_DIM, HISTORY_SEQ_DIM
from src.Prep.scaler import ArcsinhScaler

ALL_SPLITS = ("train", "train_val_s", "train_val_t", "val_id", "ood_s", "ood_t")


def set_seed(seed: int) -> None:
    """Seed globale; lo stesso seed viene passato al DataLoader."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def verify_batch(batch: dict[str, torch.Tensor]) -> None:
    """Verifica forme, finitezza, padding, maschere e posizioni dei target."""
    b = batch["history_seq"].shape[0]
    for key, dim in (("history_seq", HISTORY_SEQ_DIM), ("future_seq", FUTURE_SEQ_DIM)):
        x = batch[key]
        if x.ndim != 3 or x.shape[0] != b or x.shape[-1] != dim:
            raise AssertionError(f"Shape errata: {key}: {tuple(x.shape)}")
    expected = {
        "hist_clear_steps": (b, 3, HIST_STEP_DIM), "future_step_features": (b, 3, FUTURE_STEP_DIM),
        "history_clear_positions": (b, 3), "future_target_positions": (b, 3),
        "last_clear_target_raw": (b, 3), "last_clear_target_norm": (b, 3),
        "target_raw": (b, 3, 3), "target_norm": (b, 3, 3), "target_valid": (b, 3, 3),
        "climate_idx": (b,), "is_spatial_val": (b,), "has_target": (b,),
    }
    for key, shape in expected.items():
        if tuple(batch[key].shape) != shape:
            raise AssertionError(f"Shape errata: {key}: {tuple(batch[key].shape)} != {shape}")
    for key, x in batch.items():
        if x.is_floating_point():
            good = ~torch.isinf(x) if key == "last_clear_target_raw" else torch.isfinite(x)
            if not good.all():
                raise AssertionError(f"Valori non finiti in {key}")
    for prefix, obs_dim, pos_key in (("history", 21, "history_clear_positions"),
                                     ("future", 18, "future_target_positions")):
        seq = batch[f"{prefix}_seq"]
        valid = batch[f"{prefix}_valid_mask"]
        observed = batch[f"{prefix}_observed_mask"]
        lengths = batch[f"{prefix}_lengths"]
        if valid.dtype != torch.bool or observed.dtype != torch.bool:
            raise AssertionError("Maschere non booleane.")
        if tuple(valid.shape) != tuple(seq.shape[:2]) or tuple(observed.shape) != (*seq.shape[:2], obs_dim):
            raise AssertionError("Shape delle maschere non valida.")
        expected_valid = torch.arange(seq.shape[1], device=seq.device)[None, :] < lengths[:, None]
        if not torch.equal(valid, expected_valid) or torch.any(lengths <= 0) or torch.any(lengths > seq.shape[1]):
            raise AssertionError("Padding o lunghezze non coerenti.")
        if observed[~valid].any() or (seq[~valid] != 0).any():
            raise AssertionError("Il padding contiene osservazioni o valori non nulli.")
        pos = batch[pos_key]
        if pos.dtype != torch.long or not ((pos >= 0) & (pos < lengths[:, None])).all() or not (pos.diff(dim=1) > 0).all():
            raise AssertionError(f"Posizioni non valide: {pos_key}")
    # Coerenza tra le maschere individuali, i canali derivati e le due rappresentazioni.
    for prefix, offset, flag, pos_key in (("history", 23, 21, "history_clear_positions"),
                                          ("future", 20, 18, "future_target_positions")):
        seq = batch[f"{prefix}_seq"]
        valid_days = batch[f"{prefix}_valid_mask"]
        observed = batch[f"{prefix}_observed_mask"]
        if not torch.equal(seq[..., offset:offset + 8][valid_days], (~observed[..., :8][valid_days]).float()):
            raise AssertionError(f"Maschere meteo non coerenti: {prefix}")
        flags = torch.zeros_like(valid_days)
        flags.scatter_(1, batch[pos_key], True)
        if not torch.equal(seq[..., flag], flags.float()):
            raise AssertionError(f"Flag acquisizioni non coerenti: {prefix}")
    h_idx = batch["history_clear_positions"].unsqueeze(-1).expand(-1, -1, 21)
    f_idx = batch["future_target_positions"].unsqueeze(-1).expand(-1, -1, 18)
    if not torch.equal(batch["hist_clear_steps"][..., :21], batch["history_seq"][..., :21].gather(1, h_idx)):
        raise AssertionError("Rappresentazioni storiche non coerenti.")
    if not torch.equal(batch["future_step_features"][..., :18], batch["future_seq"][..., :18].gather(1, f_idx)):
        raise AssertionError("Rappresentazioni future non coerenti.")
    valid = batch["target_valid"]
    if not ((valid == 0) | (valid == 1)).all():
        raise AssertionError("target_valid non binaria.")
    if (valid[~batch["has_target"]] != 0).any():
        raise AssertionError("Target presenti in una finestra senza etichette.")
    if (batch["target_raw"][valid == 0] != 0).any() or (batch["target_norm"][valid == 0] != 0).any():
        raise AssertionError("Placeholder dei target mancanti non nulli.")


def inspect_split(split, data_dir, scaler, batch_size, num_workers, verbose_shapes=False, seed=SEED):
    t0 = time.perf_counter()
    loader = create_dataloader(split=split, data_dir=data_dir, scaler=scaler, batch_size=batch_size,
                               num_workers=num_workers, cache_in_ram=False, seed=seed)
    batch = next(iter(loader))
    verify_batch(batch)
    print(f"  [{loader.dataset.split:<12}] {len(loader.dataset):>6} finestre | "
          f"batch={batch['target_raw'].shape[0]:>3} | "
          f"target_valid={batch['target_valid'].mean().item():.1%} | {time.perf_counter()-t0:.2f}s")
    if verbose_shapes:
        for k, v in batch.items():
            print(f"    {k:<28} {str(tuple(v.shape)):<20} {v.dtype}")
    return len(loader.dataset)


def run_check(args, scaler):
    splits = ALL_SPLITS if args.split in (None, "all") and args.data_dir is None else (args.split,)
    if args.split == "all" and args.data_dir is not None:
        raise ValueError("Con --split all non specificare --data-dir; configurare la root DATA.")
    for i, split in enumerate(splits):
        inspect_split(split, args.data_dir, scaler, args.batch_size, args.num_workers,
                      verbose_shapes=(i == 0), seed=args.seed)
    print("Controlli sui batch superati. Non costituiscono un test di tutte le finestre trasformate.")


def run_train(args, scaler, device):
    if args.split not in (None, "train"):
        raise ValueError("Il training usa esclusivamente split='train'.")
    fit = create_dataloader("train", data_dir=args.data_dir, scaler=scaler, batch_size=args.batch_size,
                            num_workers=args.num_workers, seed=args.seed)
    val = create_dataloader("train_val", data_dir=args.data_dir, scaler=scaler, batch_size=args.batch_size,
                            num_workers=args.num_workers, seed=args.seed)
    print(f"Pronti {len(fit.dataset)} campioni di fit e {len(val.dataset)} di validation su {device}.")
    print("Training neurale non ancora collegato. Per i futuri checkpoint salvare scaler.to_dict().")


def run_eval(args, scaler, device):
    if args.split in ("all", "train"):
        raise ValueError("Modalita' eval: indicare una validation interna, uno split ufficiale di valutazione o custom.")
    split = args.split if args.split is not None else (None if args.data_dir is not None else "val_id")
    inspect_split(split, args.data_dir, scaler, args.batch_size, args.num_workers, True, args.seed)
    print(f"Dataset di inferenza pronto su {device}; modello ed evaluator ancora da collegare.")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("check", "train", "eval"), default="check")
    ap.add_argument("--split", default=None, help="train, train_val_s, train_val_t, val_id, ood_s, ood_t, custom, all")
    ap.add_argument("--data-dir", default=None, help="Root ufficiale o percorso esterno per custom")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--scaler-mode", choices=("official", "fit_only"), default=None)
    group.add_argument("--scaler-path", default=None, help="Statistiche salvate dal training (JSON)")
    ap.add_argument("--save-scaler", default=None, help="Esporta lo scaler in un nuovo JSON fuori da DATA")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    if args.batch_size <= 0 or args.num_workers < 0:
        ap.error("batch-size positivo e num-workers non negativo richiesti.")
    # In inferenza non ricalcolare statistiche e non assumere quale scaler sia stato usato.
    is_custom_check = (args.mode == "check" and
                       ((args.split is not None and args.split not in SPLIT_SUBFOLDER_NAMES and args.split != "all")
                        or (args.split is None and args.data_dir is not None)))
    if args.mode == "eval" or is_custom_check:
        if args.scaler_path is None and args.scaler_mode != "official":
            ap.error("Per inferenza specificare --scaler-path o --scaler-mode official se usato nel training.")
    return args


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    print(f"GreenEarthNet | mode={args.mode} | device={device} | DATA_DIR={DATA_DIR}", flush=True)
    if args.scaler_path is not None:
        scaler = ArcsinhScaler.from_json(args.scaler_path)
    elif (args.scaler_mode or DEFAULT_SCALER_MODE) == "fit_only":
        print("Stima scaler sulle sole finestre di fit...", flush=True)
        scaler = ArcsinhScaler.fit_on_train()
    else:
        scaler = ArcsinhScaler()
    print(f"Scaler: {scaler.source} | seed: {args.seed}", flush=True)
    if args.save_scaler:
        print("Scaler salvato:", scaler.to_json(args.save_scaler))
    if args.mode == "check":
        run_check(args, scaler)
    elif args.mode == "train":
        run_train(args, scaler, device)
    else:
        run_eval(args, scaler, device)


if __name__ == "__main__":
    main()
