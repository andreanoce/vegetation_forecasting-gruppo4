"""Specializzazione climatica CNN-GRU-D: adattamento di Modelli/finetune.py
(commit dbc403f6). Confronti a budget fisso; solo fit e selection interne.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

from src.modeling.finetune import execute, freeze_encoder, train_variant


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--base-ckpt", type=Path, required=True)
    ap.add_argument("--climate", required=True, help="Classe Koppen; auto solo debug.")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--val-batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="Limite di finestre per variante; debug.")
    ap.add_argument("--freeze-encoder", action="store_true", help="Congela i pesi di CNN ed encoder nelle due varianti preaddestrate.")
    args = ap.parse_args()
    if (min(args.epochs, args.batch, args.val_batch) < 1 or args.limit < 0 or
            not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.wd) or args.wd < 0):
        ap.error("Epoche, batch e lr positivi; limit e wd non negativi.")
    return args


def main():
    execute(parse_args())


if __name__ == "__main__":
    main()
