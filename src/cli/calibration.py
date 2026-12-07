"""Calibrazione empirica di riferimento, NON il modulo originale di Gabriele.

Fattori per indice in scala raw. La stima operativa usa le finestre interne
riservate e viene avviata dal Final Protocol dopo il freeze della selezione.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.modeling.calibration import (
    NOMINAL, SCHEME, CalibratedModel, fit_interval_scale, scale_intervals, wrap_checkpoint,
)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--base-ckpt", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()
    if args.batch < 1:
        ap.error("Batch positivo richiesto.")
    return args


def main():
    from src.protocol.experiment_manifest import guard_calibration_stage

    parse_args()
    guard_calibration_stage()


if __name__ == "__main__":
    main()
