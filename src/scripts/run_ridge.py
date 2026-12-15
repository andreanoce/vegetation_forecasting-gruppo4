from __future__ import annotations
import argparse
from pathlib import Path

from src.evaluation.endpoints import RIDGE_NAMES as NAMES
from src.evaluation.ridge_runner import execute, extract


def parse_args(argv=None):
    """Legge gli argomenti da riga di comando."""
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--scaler-path', type=Path, required=True)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--limit', type=int, default=128, help='0 = fit intero (esplicito); default debug.')
    p.add_argument('--checkpoint', type=Path, help='Reload del modello Ridge, senza fit.')
    a = p.parse_args(argv)
    if a.limit < 0 or a.limit in (1, 2):
        p.error('Limit >=3 oppure 0 per fit intero.')
    return a


def main(argv=None):
    """Avvia il training della Ridge."""
    execute(parse_args(argv))


if __name__ == "__main__":
    main()
