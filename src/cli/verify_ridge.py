"""Controlla artefatti Ridge, reload esatto e popolazioni appaiate con P.5.2."""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np

from src.protocol.experiment_manifest import MANIFEST_SHA256
from src.core.artifacts import read_json
from src.core.validation import require
from src.evaluation.artifact_validation import check_prediction
from src.evaluation.endpoints import RIDGE_NAMES as NAMES
from src.evaluation.ridge_verification import same_population, verify
from src.protocol.inputs import INTERNAL as SPLITS


def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--reload',type=Path)
    p.add_argument('--reference-p52',type=Path,help='Sessione P.5.2 gia verificata; confronta solo dati, non codice o performance.')
    a=p.parse_args(); state,ck,records=verify(a.run_dir)
    if a.reload:
        st2,ck2,other=verify(a.reload)
        require(ck2==ck and st2['checkpoint_sha256']==state['checkpoint_sha256'], 'Reload checkpoint diverso.')
        for key in records:
            same_population(records[key],other[key]); require(np.array_equal(records[key][3],other[key][3]), 'Reload non identico.')
        print('OK: reload esatto di tutti i quantili e report appaiati.')
    if a.reference_p52:
        ref=a.reference_p52; rs=read_json(ref/'session.json')
        require(rs['status']=='completed' and rs['manifest_sha256']==MANIFEST_SHA256 and read_json(ref/'scaler.json')==ck['scaler'], 'Reference P.5.2 non coerente.')
        name=next(iter(rs['runs'])); folder=ref/name
        require(rs['runs'][name]['status']=='verified', 'Run reference non verificato.')
        for split in SPLITS:
            report=read_json(folder/f'{name}_{split}_metrics.json')
            data=report['metadata']['data']; r=check_prediction(folder/f'{name}_{split}_predictions.npz',data,report)
            same_population(records[(split,NAMES[0])],r)
        print('OK: selection identica alla sessione neurale P.5.2 (ID, target, maschere).')
    print('VALIDAZIONE P.5.3: nessuna evaluation ufficiale.')

if __name__=='__main__': main()
