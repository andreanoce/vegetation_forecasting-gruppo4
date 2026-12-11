"""Freeze -> calibrazione riservata -> evaluation ufficiale. Nessun training.

La vecchia CLI src.scripts.train resta bloccata sugli split ufficiali. Qui l'accesso
avviene solo dopo verifica dei due manifest e consenso esplicito alla fase V.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

if __name__ == "__main__":
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"

from src.protocol import final_protocol as f
from src.protocol.experiment_manifest import load_manifest
from src.core.validation import require
from src.protocol.final_workflow import (
    calibrate, evaluate_neural, evaluate_official, final_predictions, freeze, internal_datasets,
    load_endpoints, metric_rows, official_dir, population, predict_hidden, ridge_inputs, start_dir,
)


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False);sub=p.add_subparsers(dest='mode',required=True)
    d=sub.add_parser('check-debug',allow_abbrev=False);d.add_argument('--ckpt',type=Path,required=True)
    a=sub.add_parser('freeze',allow_abbrev=False);a.add_argument('--approval',type=Path,required=True);a.add_argument('--run-dir',type=Path,required=True)
    for mode in ('check-selection','calibrate','check-final','evaluate','predict-hidden'):
        a=sub.add_parser(mode,allow_abbrev=False);a.add_argument('--manifest',type=Path,required=True);a.add_argument('--sha256',required=True)
        if mode in ('check-selection','check-final'):
            a.add_argument('--legacy-readonly',action='store_true',help='Ispeziona le copie congelate v1.')
        if mode == 'check-final':
            a.add_argument('--legacy-selection',type=Path,help='Copia spostata del freeze di selezione v1.')
        if mode in ('calibrate','predict-hidden'):a.add_argument('--run-dir',type=Path,required=True)
        if mode=='calibrate':
            a.add_argument('--retry-reason')
            a.add_argument('--workers-stopped', action='store_true')
        if mode=='evaluate':a.add_argument('--execute-official',action='store_true');a.add_argument('--retry-reason')
        if mode=='predict-hidden':
            a.add_argument('--execute-hidden',action='store_true');a.add_argument('--data-dir',type=Path,required=True)
            a.add_argument('--trusted-npz',action='store_true',help='Abilita pickle per NPZ custom fidati.')
    args = p.parse_args(argv)
    if getattr(args, 'legacy_selection', None) is not None and not args.legacy_readonly:
        p.error('--legacy-selection richiede --legacy-readonly.')
    return args


def main(argv=None):
    os.environ['PYTORCH_ENABLE_MPS_FALLBACK']='0'
    a=parse_args(argv)
    if a.mode=='check-debug':
        from types import SimpleNamespace
        from src.protocol.experiment_manifest import guard_stage,guard_calibration_stage
        ck=f.load_fixed_checkpoint(a.ckpt)
        require(ck['debug'] is True and ck['args']['limit']>0,'Serve un checkpoint debug P.5.5.')
        for name,call in (('freeze',lambda:f.validate_full_checkpoint(ck,load_manifest(),f.protocol_identity(clean=False),ck['scaler'],ck['name'],42,256,'mps')),
                          ('calibration legacy',lambda:guard_calibration_stage(ck)),
                          ('evaluation legacy',lambda:guard_stage(SimpleNamespace(official_final=True,split='val_id')))):
            try:call()
            except ValueError as exc:print(f'OK: {name} bloccato ({exc}).')
            else:raise RuntimeError(f'Gate {name} non attivo.')
        print('VALIDAZIONE P.5.6: checkpoint debug rifiutato, nessun accesso a calibration/test.')
    elif a.mode=='freeze':freeze(a.approval,a.run_dir)
    elif a.mode=='check-selection':
        if a.legacy_readonly:
            f.inspect_legacy_selection(a.manifest,a.sha256)
            print('Freeze storico verificato in sola lettura; non autorizza calibration.')
        else:
            f.read_selection(a.manifest,a.sha256);print('Freeze selezione verificato; nessun accesso ufficiale.')
    elif a.mode=='calibrate':
        calibrate(a.manifest, a.sha256, a.run_dir,
                  retry_reason=a.retry_reason,
                  workers_stopped=a.workers_stopped)
    elif a.mode=='check-final':
        if a.legacy_readonly:
            f.inspect_legacy_final(a.manifest,a.sha256,selection_path=a.legacy_selection)
            print('Impronte e legami del freeze storico verificati in sola lettura.')
        else:
            f.read_final(a.manifest,a.sha256);print('Freeze finale verificato; nessun accesso ufficiale.')
    elif a.mode=='evaluate':evaluate_official(a.manifest,a.sha256,execute=a.execute_official,retry_reason=a.retry_reason)
    else:predict_hidden(a.manifest,a.sha256,a.data_dir,a.run_dir,execute=a.execute_hidden,trusted_npz=a.trusted_npz)

if __name__=='__main__':main()
