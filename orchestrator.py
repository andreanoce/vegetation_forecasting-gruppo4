import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch

from src.config import DATA_DIR, SEED
from src.Prep.dataset import create_dataloader
from src.Prep.preprocessing import (
    FUTURE_SEQ_DIM,
    FUTURE_STEP_DIM,
    HIST_STEP_DIM,
    HISTORY_SEQ_DIM,
)
from src.Prep.scaler import ArcsinhScaler

ALL_SPLITS = ("train", "train_val_s", "train_val_t", "val_id", "ood_s", "ood_t")


def set_seed(seed: int) -> None:
    """Imposta il seed per la riproducibilità su Python, NumPy e PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def verify_batch(batch: dict[str, torch.Tensor]) -> None:
    """Verifica shape attese e integrità numerica (zero NaN/Inf) su un batch."""
    expected_dims = {
        "history_seq": HISTORY_SEQ_DIM,
        "future_seq": FUTURE_SEQ_DIM,
        "hist_clear_steps": HIST_STEP_DIM,
        "future_step_features": FUTURE_STEP_DIM,
    }
    for key, expected_dim in expected_dims.items():
        actual_dim = batch[key].shape[-1]
        if actual_dim != expected_dim:
            raise AssertionError(
                f"Dimensione inattesa per '{key}': attesa {expected_dim}, trovata {actual_dim}."
            )

    for key, tensor in batch.items():
        if key == "last_clear_target_raw":
            # Unico tensore in cui eventuali NaN sono ammessi (indice mai osservato -> escluso dal MASE)
            continue
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise AssertionError(f"Rilevati valori NaN o Inf nel tensore '{key}'.")


def inspect_split(
    split: str | None,
    data_dir: str | None,
    scaler: ArcsinhScaler,
    batch_size: int,
    num_workers: int,
    verbose_shapes: bool = False,
    seed: int = SEED,
) -> None:
    """Carica uno split, estrae un batch di prova e stampa il riepilogo del preprocessing."""
    label = split if split is not None else f"custom ({data_dir})"
    t0 = time.perf_counter()

    loader = create_dataloader(
        split=split,
        data_dir=data_dir,
        scaler=scaler,
        batch_size=batch_size,
        num_workers=num_workers,
        cache_in_ram=False,
        seed=seed,
    )
    batch = next(iter(loader))
    verify_batch(batch)
    elapsed = time.perf_counter() - t0

    n_samples = len(loader.dataset)
    valid_target_pct = batch["target_valid"].mean().item() * 100.0
    valid_last_pct = torch.isfinite(batch["last_clear_target_raw"]).float().mean().item() * 100.0

    print(
        f"  [{label:<12}] {n_samples:>6} finestre | "
        f"batch={batch['target_raw'].shape[0]:>3} | "
        f"target_valid={valid_target_pct:5.1f}% | "
        f"last_clear_ok={valid_last_pct:5.1f}% | "
        f"{elapsed:.2f}s"
    )

    if verbose_shapes:
        print("\n  Dettaglio tensori del batch:")
        for key, tensor in batch.items():
            print(f"    - {key:<26} shape={str(tuple(tensor.shape)):<18} dtype={tensor.dtype}")
        print()


def run_check(args: argparse.Namespace, scaler: ArcsinhScaler) -> None:
    """Esegue il sanity check completo del preprocessing."""
    print("[1/2] Avvio verifica preprocessing...")

    if args.data_dir is not None and args.split is None:
        inspect_split(
            split=None,
            data_dir=args.data_dir,
            scaler=scaler,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            seed=args.seed,
            verbose_shapes=True,
        )
    elif args.split is not None and args.split != "all":
        inspect_split(
            split=args.split,
            data_dir=args.data_dir,
            scaler=scaler,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            verbose_shapes=True,
            seed=args.seed,
        )
    else:
        for idx, split_name in enumerate(ALL_SPLITS):
            inspect_split(
                split=split_name,
                data_dir=args.data_dir,
                scaler=scaler,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                verbose_shapes=(idx == 0),
                seed=args.seed,
            )

    print("[2/2] Verifica completata: tutti i batch sono validi e pronti per il modello.")


def run_train(args: argparse.Namespace, scaler: ArcsinhScaler, device: torch.device) -> None:
    """Scheletro per il training (qui si innesteranno i modelli sviluppati dal gruppo)."""
    print("[1/2] Preprocessing e caricamento DataLoader di training e validazione...")
    train_loader = create_dataloader(
        split="train",
        data_dir=args.data_dir,
        scaler=scaler,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    val_loader = create_dataloader(
        split="train_val",
        data_dir=args.data_dir,
        scaler=scaler,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    print(
        f"      Pronti {len(train_loader.dataset)} campioni di train e "
        f"{len(val_loader.dataset)} di validazione su {device}."
    )
    print(
        "[2/2] Nessun modello ancora collegato: quando i modelli in src/Models/ saranno pronti, "
        "riceveranno direttamente 'train_loader' e 'val_loader'."
    )


def run_eval(args: argparse.Namespace, scaler: ArcsinhScaler, device: torch.device) -> None:
    """Scheletro per la valutazione (pronto per src/Eval/ e per l'Hidden Test Set)."""
    eval_split = args.split if args.split not in (None, "all") else (None if args.data_dir else "val_id")
    print(f"[1/2] Caricamento dataset di valutazione (split={eval_split}, data_dir={args.data_dir})...")
    eval_loader = create_dataloader(
        split=eval_split,
        data_dir=args.data_dir,
        scaler=scaler,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    print(f"      Pronti {len(eval_loader.dataset)} campioni per l'inferenza su {device}.")
    print(
        "[2/2] Modulo src/Eval/ non ancora collegato: qui verranno calcolate "
        "baseline di persistenza, metriche e grafici."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Orchestratore principale per GreenEarthNet Vegetation Forecasting."
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="check",
        choices=("check", "train", "eval"),
        help="Modalità di esecuzione: check (verifica preprocessing), train, eval.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        help="Split specifico (es. train, val_id, ood_s, ood_t) oppure 'all' in modalità check.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Percorso custom della cartella dati o dell'Hidden Test Set.",
    )
    parser.add_argument(
        "--scaler-path",
        type=str,
        default=None,
        help="Percorso opzionale a un file scaler.json alternativo.",
    )
    parser.add_argument("--batch-size", type=int, default=128, help="Dimensione del batch.")
    parser.add_argument("--num-workers", type=int, default=0, help="Worker PyTorch (0 consigliato su Windows).")
    parser.add_argument("--seed", type=int, default=SEED, help="Seed globale per riproducibilità.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 72)
    print("GreenEarthNet Vegetation Forecasting - Pipeline Orchestrator")
    print(f"Modalità  : {args.mode}")
    print(f"Device    : {device}")
    print(f"DATA_DIR  : {Path(args.data_dir).resolve() if args.data_dir else DATA_DIR}")
    print("=" * 72)

    scaler = ArcsinhScaler(scaler_path=args.scaler_path)

    if args.mode == "check":
        run_check(args, scaler)
    elif args.mode == "train":
        run_train(args, scaler, device)
    elif args.mode == "eval":
        run_eval(args, scaler, device)


if __name__ == "__main__":
    main()