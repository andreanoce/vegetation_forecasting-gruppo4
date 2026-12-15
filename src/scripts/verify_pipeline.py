from __future__ import annotations
import argparse
import csv
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from src.protocol.pipeline import verify_run
from src.evaluation.artifact_validation import check_prediction
from src.evaluation.endpoints import PERSISTENCE_BASELINES as BASELINES
from src.modeling.checkpoints import load_fixed_checkpoint
from src.modeling.registry import HISTORICAL_MODELS as MODELS
from src.protocol.inputs import INTERNAL
from src.core.artifacts import read_json, sha256
from src.core.validation import require


def verify_reload(path, result, model, split='train_val'):
    """Verifica che il modello ricaricato dia lo stesso report."""
    ck = result['ck']
    report = read_json(path/f'{model}_{split}_metrics.json')
    meta = report['metadata']
    require(meta['checkpoint']['sha256'] == result['checkpoint_sha256'] and
            meta['data'] == ck['provenance']['validation'][split] and meta['scaler'] == ck['scaler'],
            'Reload con checkpoint, dati o scaler diversi.')
    original_report = next(r for r in result['reports'] if r['metadata']['model_name']==model and r['metadata']['split']==split)
    require(meta['device']==original_report['metadata']['device'], 'Confrontare lo stesso backend.')
    require(meta.get('metric_schema') == original_report['metadata'].get('metric_schema'), 'Reload con schema metriche diverso.')
    old = result['records'][(split,model)]
    new = check_prediction(path/f'{model}_{split}_predictions.npz',ck['provenance']['validation'][split],report)
    require(old[0]==new[0] and np.array_equal(old[1],new[1],equal_nan=True) and
            np.array_equal(old[2],new[2]) and np.array_equal(old[3],new[3]),
            'Reload non identico; verificare batch size, backend e codice.')
    print(f'OK: {model} reload identico su {split} (ID, target, maschere, quantili).')


def main():
    """Verifica gli output della pipeline."""
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--reload-cnn',type=Path)
    p.add_argument('--reload-tft',type=Path)
    a=p.parse_args();root=a.run_dir.resolve();state=read_json(root/'session.json')
    require(state['schema']=='greenearthnet.integration_session.v1' and state['status']=='completed','Sessione non completata.')
    require(sha256(root/'scaler.json')==state['scaler_sha256'],'Scaler sessione alterato.')
    scaler=read_json(root/'scaler.json');names=list(state['runs']);results={}
    require(names and all(n in MODELS for n in names),'Modelli di sessione non validi.')
    for name in names:
        require(state['runs'][name]['status']=='verified','Run non verificato.')
        ck=load_fixed_checkpoint(root/name/'best.pt')
        result=verify_run(root/name,name,SimpleNamespace(**ck['args']),scaler)
        require(result['checkpoint_sha256']==state['runs'][name]['checkpoint_sha256'],'Checkpoint alterato.')
        results[name]=result
    first=results[names[0]]
    for name,result in list(results.items())[1:]:
        require(result['ck']['provenance']==first['ck']['provenance'] and result['ck']['scaler']==first['ck']['scaler'], 'Run non appaiati.')
        for s in INTERNAL:
            x,y=first['records'][(s,names[0])],result['records'][(s,name)]
            require(x[0]==y[0] and np.array_equal(x[1],y[1],equal_nan=True) and np.array_equal(x[2],y[2]),'Target o ID non appaiati.')
            for b in BASELINES:
                require(np.array_equal(first['records'][(s,b)][3],result['records'][(s,b)][3]),'Baseline non identiche.')
    expected={(n,s) for n in (*names,*BASELINES) for s in INTERNAL}
    for file in ('comparison.csv','comparison_macro.csv'):
        with (root/file).open(newline='') as f: rows=list(csv.DictReader(f))
        require(len(rows)==state['comparison_rows']==len(expected) and {(r['model'],r['split']) for r in rows}==expected,'Tabella comune incompleta o duplicata.')
        for row in rows:
            name,split=row['model'],row['split']; rsource=results[name] if name in results else first
            report=next(r for r in rsource['reports'] if r['metadata']['model_name']==name and r['metadata']['split']==split)
            metrics=report['macro_overall' if file=='comparison_macro.csv' else 'overall']
            schema = report['metadata'].get('metric_schema')
            if schema is not None:
                from src.evaluation.evaluator import DEFAULT_SUMMARY_METRICS
                require(row.get('metric_schema') == schema and
                        row.get('forecast_kind') == report['metadata'].get('forecast_kind'), 'Schema CSV non coerente.')
                for key in DEFAULT_SUMMARY_METRICS:
                    require(key in row, f'Metrica mancante nel CSV: {key}')
                    value = metrics.get(key)
                    if value is None:
                        require(row[key] == '', f'Metrica non applicabile: {key}')
                    else:
                        require(np.isclose(float(row[key]),float(value),rtol=1e-8,atol=1e-12),f'{file}: {name}/{split}/{key} non coincide.')
            else:
                for key in ('mae','rmse','crps','picp','mpiw'):
                    if key in row and metrics.get(key) is not None:
                        require(np.isclose(float(row[key]),float(metrics[key]),rtol=1e-8,atol=1e-12),f'{file}: {name}/{split}/{key} non coincide.')
    print(f'OK: {len(names)} modelli, {len(expected)} report, baseline uniche, hash, scaler e popolazioni appaiate.')
    for path,name in ((a.reload_cnn,'cnn_grud'),(a.reload_tft,'tft')):
        if path is not None:
            require(name in results,'Modello assente dalla sessione.')
            verify_reload(path,results[name],name)
    print('VALIDAZIONE P.5.2: artefatti della sessione verificati.')


if __name__=='__main__':main()
