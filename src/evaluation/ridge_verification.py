from __future__ import annotations

import csv
from pathlib import Path
import numpy as np
from src.evaluation.artifact_validation import check_prediction
from src.core.artifacts import read_json, sha256
from src.core.validation import require
from src.protocol.experiment_manifest import MANIFEST_SHA256, SUBSET_SEED
from src.evaluation.endpoints import RIDGE_NAMES as NAMES
from src.protocol.inputs import INTERNAL as SPLITS


def same_population(a, b):
    """Verifica che due popolazioni coincidano."""
    require(a[0]==b[0] and np.array_equal(a[1],b[1],equal_nan=True)
            and np.array_equal(a[2],b[2]), 'Popolazioni non appaiate.')


def verify(root):
    """Verifica una sessione Ridge completata."""
    state=read_json(root/'session.json'); ck=read_json(root/'ridge.json')
    require(state['schema']=='greenearthnet.ridge_session.v1' and state['status']=='completed', 'Sessione non completata.')
    require(sha256(root/'ridge.json')==state['checkpoint_sha256'] and sha256(root/'scaler.json')==state['scaler_sha256']
            and sha256(root/'split_manifest.json')==MANIFEST_SHA256, 'Artefatti alterati.')
    require(ck['manifest_sha256']==state['manifest_sha256']==MANIFEST_SHA256 and ck['subset_seed']==state['subset_seed']==SUBSET_SEED
            and ck['scaler']==read_json(root/'scaler.json') and ck['fit']['split']=='train' and ck['limit']==state['limit']
            and ck['debug']==state['debug'] and ck['code_sha256']==state['code']['code_sha256']
            and ck['runner_sha256']==state['runner_sha256'], 'Provenienza non coerente.')
    bank=ck['oof']; n=ck['fit']['n_windows']; folds=bank['folds']
    require(len(folds)==3 and bank['fit_ids_sha256']==ck['fit']['ids_sha256'] and sum(f['n_test'] for f in folds)==n, 'Banca non OOF.')
    all_areas=set()
    for f in folds:
        a,b=set(f['train_areas']),set(f['test_areas'])
        require(not a&b and not all_areas&b and f['n_train']+f['n_test']==n, 'Fold sovrapposti.')
        all_areas|=b
    for f in folds:
        require(set(f['train_areas'])|set(f['test_areas'])==all_areas, 'Fold non esaustivi.')
    records={}; reports={}
    for split in SPLITS:
        for name in NAMES:
            prefix=root/f'{name}_{split}'; report=read_json(Path(str(prefix)+'_metrics.json')); meta=report['metadata']
            require(meta['model_name']==name and meta['split']==split and meta['checkpoint']['sha256']==state['checkpoint_sha256']
                    and meta['baseline_fit']==ck['fit'] and meta['scaler']==ck['scaler'] and meta['data']['split']==split, 'Report incoerente.')
            if meta.get('metric_schema') is not None:
                require(meta.get('forecast_kind') == ('probabilistic' if name==NAMES[1] else 'point_only'),
                        'Tipo forecast Ridge non coerente.')
            record=check_prediction(Path(str(prefix)+'_predictions.npz'),meta['data'],report)
            if name!=NAMES[1]:
                require((record[3][...,0]==record[3][...,-1]).all(), 'Baseline point-only non degenere.')
            if name!=NAMES[0]: same_population(records[(split,NAMES[0])],record)
            records[(split,name)]=record; reports[(split,name)]=report
    for filename in ('comparison.csv','comparison_macro.csv'):
        with (root/filename).open(newline='',encoding='utf-8') as f: rows=list(csv.DictReader(f))
        require(len(rows)==3*len(SPLITS) and {(r['split'],r['model']) for r in rows}==set(records), 'Confronto incompleto.')
        schemas = {r['metadata'].get('metric_schema') for r in reports.values()}
        require(len(schemas)==1, 'Sessione Ridge con metriche miste.')
        for row in rows:
            report = reports[(row['split'], row['model'])]
            meta = report['metadata']
            if meta.get('metric_schema') is not None:
                from src.evaluation.evaluator import DEFAULT_SUMMARY_METRICS
                require(row.get('metric_schema') == meta['metric_schema'] and row.get('forecast_kind') == meta['forecast_kind'],
                        'Schema confronto Ridge non coerente.')
                metrics = report['macro_overall' if filename=='comparison_macro.csv' else 'overall']
                for key in DEFAULT_SUMMARY_METRICS:
                    require(key in row, f'Metrica Ridge mancante: {key}')
                    value = metrics.get(key)
                    if value is None:
                        require(row[key] == '', f'Metrica Ridge non applicabile: {key}')
                    else:
                        require(np.isclose(float(row[key]),float(value),rtol=1e-8,atol=1e-12),f'Metrica Ridge incoerente: {key}')
    print('OK: report Ridge, 3 fold OOF disgiunti, artefatti e popolazioni verificati.')
    return state,ck,records
