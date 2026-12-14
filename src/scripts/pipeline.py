from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.core.paths import output_path
from src.core.runtime import run_child
from src.core.validation import require
from src.modeling.checkpoints import load_fixed_checkpoint
from src.modeling.registry import AVAILABLE_MODELS as MODEL_CHOICES, HISTORICAL_MODELS as MODELS
from src.protocol.inputs import INTERNAL, prepare_scaler
from src.protocol.pipeline import (
    BASELINES, check_batches, check_prediction, combine_runs, execute_pipeline, inference_command,
    read_json, sha256, training_commands, verify_run, write_json,
)


def parse_args(argv=None):
    """Legge gli argomenti da riga di comando."""
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument('--mode', choices=('check', 'pipeline', 'train', 'eval', 'predict'), default='check')
    ap.add_argument('--model', choices=(*MODEL_CHOICES, 'all'), default=None)
    ap.add_argument('--split', choices=('train', *INTERNAL, 'all', 'custom'))
    ap.add_argument('--data-dir', type=Path, help='Solo predict custom esterno a DATA.')
    ap.add_argument('--trusted-npz', action='store_true', help='Abilita pickle per NPZ custom fidati.')
    ap.add_argument('--run-dir', type=Path)
    ap.add_argument('--scaler-path', type=Path, help='Scaler fit-only esistente; solo check/pipeline.')
    ap.add_argument('--save-scaler', type=Path, help='Solo check; nuovo JSON fit-only.')
    ap.add_argument('--scaler-mode', choices=('fit_only',), help='Lo scaler ufficiale non e ammesso in P.5.2.')
    ap.add_argument('--ckpt', type=Path)
    ap.add_argument('--batch-size', '--batch', dest='batch', type=int, default=128)
    ap.add_argument('--val-batch', type=int, default=128)
    ap.add_argument('--num-workers', type=int, default=0)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto')
    ap.add_argument('--limit', type=int, default=None, help='Default pipeline: 128 finestre di debug; 0: fit completo esplicito.')
    ap.add_argument('--epochs', type=int, default=None, help='Default pipeline: 1 epoca di debug.')
    ap.add_argument('--plots', action='store_true')
    ap.add_argument('--dry-run', action='store_true', help='Stampa i comandi senza leggere DATA o scrivere file.')
    a = ap.parse_args(argv)
    if min(a.batch, a.val_batch) < 1 or a.num_workers < 0 or a.seed < 0 or a.seed >= 2**32:
        ap.error('Batch positivi, workers non negativi e seed in [0,2**32).')
    if a.trusted_npz and a.mode != 'predict':
        ap.error('--trusted-npz richiede predict custom.')
    if a.mode in ('pipeline', 'train'):
        if a.run_dir is None or any(x is not None for x in (a.split, a.ckpt, a.data_dir, a.save_scaler)):
            ap.error('Pipeline/train richiede run-dir e non accetta split, ckpt, data-dir, save-scaler.')
        if a.limit == 0 and a.epochs is None:
            ap.error('Per il fit completo indicare esplicitamente --epochs.')
        a.limit = 128 if a.limit is None else a.limit
        a.epochs = 1 if a.epochs is None else a.epochs
        if a.limit < 0 or a.epochs < 1:
            ap.error('Limit non negativo ed epochs positivo.')
        a.model = a.model or 'all'
    elif a.mode == 'check':
        if any(x is not None for x in (a.model, a.ckpt, a.data_dir, a.run_dir, a.limit, a.epochs)) or a.plots or a.split == 'custom':
            ap.error('Check: solo scaler e split interni (all = fit e due selection).')
        if a.scaler_path and a.save_scaler:
            ap.error('Indicare scaler-path o save-scaler, non entrambi.')
        a.split = a.split or 'all'
    else:
        if a.run_dir is None or a.ckpt is None or any(x is not None for x in (a.model, a.scaler_path, a.scaler_mode, a.save_scaler, a.limit, a.epochs)):
            ap.error('Eval/predict richiedono ckpt e run-dir; ricetta e scaler dal checkpoint.')
        if a.mode == 'eval' and (a.split not in INTERNAL or a.data_dir is not None):
            ap.error('Eval solo su una delle due selection interne.')
        if a.mode == 'predict' and (a.split != 'custom' or a.data_dir is None or a.plots):
            ap.error('Predict solo custom esterno, senza metriche o grafici; serve data-dir.')
    return a


def main(argv=None):
    """Esegue la pipeline nella modalita' richiesta."""
    args = parse_args(argv)
    if args.dry_run:
        if args.mode == 'check':
            print('Check interno: fit/selection, manifest e scaler fit-only; nessun forward.')
        else:
            root = args.run_dir.expanduser().resolve()
            commands = training_commands(args, root) if args.mode in ('pipeline', 'train') else {'inference': inference_command(args, root)}
            print(json.dumps(commands, indent=2))
        return
    from src.config import DATA_DIR, PROJECT_ROOT
    if args.mode == 'check':
        check_batches(args, DATA_DIR)
    else:
        root = output_path(args.run_dir, DATA_DIR, args.data_dir)
        if args.mode in ('pipeline', 'train'):
            execute_pipeline(args, root, PROJECT_ROOT)
        else:
            ck = load_fixed_checkpoint(args.ckpt)
            if args.mode == 'predict':
                require(ck['debug'], 'Predict custom non-debug sospeso fino al freeze.')
            run_child(inference_command(args, root), PROJECT_ROOT)


if __name__ == "__main__":
    main()
