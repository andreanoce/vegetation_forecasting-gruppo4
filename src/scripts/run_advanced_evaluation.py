from __future__ import annotations

import argparse
from pathlib import Path

from src.evaluation.advanced_runner import build_tables, execute, source_sessions, validation_rows
from src.evaluation.advanced_sessions import (
    POINT_ONLY, SCHEMA, TABLES, load_populations, population_from_dataset, same_array, verify_record,
)
from src.evaluation.endpoints import RIDGE_NAMES


def parse_args(argv=None):
    """Legge gli argomenti da riga di comando."""
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--neural-run', type=Path, required=True)
    p.add_argument('--ridge-run', type=Path, required=True)
    p.add_argument('--run-dir', type=Path, required=True)
    return p.parse_args(argv)


def main(argv=None):
    """Avvia la valutazione avanzata."""
    args = parse_args(argv)
    execute(args.neural_run, args.ridge_run, args.run_dir)


if __name__ == "__main__":
    main()
