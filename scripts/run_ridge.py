"""Esecuzione P.5.3 su fit e selection fissi; niente calibration o split ufficiali."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

from src.Eval.ridge import (H, W, fit_ridge, fit_oof, predict_quantiles,
                            window_features, hash_ids)

NAMES = ('ridge_history_point', 'ridge_history_oof', 'ridge_weather_future_point')


def extract(dataset, *, fit=False):
    """Accesso alle finestre gia' validate dalla Foundation, non nuova lettura NPZ."""
    from src.Eval.contracts import dataset_indices, dataset_provenance
    root, idx = dataset_indices(dataset)
    if root.split not in (('train',) if fit else ('train_val_s', 'train_val_t')):
        raise ValueError('Partizione non autorizzata per P.5.3.')
    provenance = dataset_provenance(dataset, fit=fit)
    x, last, y, valid, ids, areas, climate, leads = [], [], [], [], [], [], [], []
    for i in idx:
        w = root._windows[i]
        if not w.has_target:
            raise ValueError('Run supervisionato: etichette obbligatorie.')
        row, anchor = window_features(w.history, w.future, w.history_mask, w.future_mask, w.positions)
        x.append(row); last.append(anchor)
        mask = ~w.target_mask
        y.append(np.where(mask, w.target, 0)); valid.append(mask)
        ids.append(root.sample_ids[i]); areas.append(str(root.area[i])); climate.append(str(root.climate[i]))
        leads.append(np.asarray(w.positions)+1)
    if hash_ids(ids) != provenance['ids_sha256']:
        raise ValueError('Identita del dataset non conforme.')
    return dict(x=np.asarray(x), last=np.asarray(last), y=np.asarray(y), valid=np.asarray(valid),
                ids=np.asarray(ids), areas=np.asarray(areas), climate=np.asarray(climate), leads=np.asarray(leads),
                provenance=provenance)


def parse_args(argv=None):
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
    from Modelli.pipeline import prepare_scaler, output_path, write_json, sha256, check_prediction
    from Modelli.experiment_manifest import (MANIFEST_PATH, MANIFEST_SHA256, SUBSET_SEED,
                                             check_partition, split_fixed_validation)
    from Modelli.advanced_protocol import sample_subset
    from Modelli.training import code_identity
    from src.Prep.dataset import GreenEarthNetDataset
    from src.config import DATA_DIR, CLIMATE_TO_IDX
    from src.Eval import build_comparison_table
    from src.Eval.report_metrics import compute_all_metrics
    from src.Eval.evaluator import save_evaluation_results
    from src.Eval.report_schema import metric_inputs, metric_metadata
    a = parse_args(argv)
    out = output_path(a.run_dir, DATA_DIR)
    out.mkdir(parents=True, exist_ok=False)
    state = {'schema': 'greenearthnet.ridge_session.v1', 'status': 'running', 'scope': 'internal_only',
             'limit': a.limit, 'debug': bool(a.limit), 'manifest_sha256': MANIFEST_SHA256,
             'subset_seed': SUBSET_SEED, 'code': code_identity(), 'runner_sha256': sha256(Path(__file__))}
    write_json(out/'session.json', state)
    t0 = time.perf_counter()
    try:
        scaler, manifest = prepare_scaler(a.scaler_path)
        scaler.to_json(out/'scaler.json')
        shutil.copyfile(MANIFEST_PATH, out/'split_manifest.json')
        state['scaler_sha256'] = sha256(out/'scaler.json')
        if a.checkpoint is None:
            ds = GreenEarthNetDataset('train', scaler=scaler, climate_dropout_prob=0, weather_dropout_prob=0)
            check_partition(ds, manifest, 'fit')
            fit = extract(sample_subset(ds, a.limit, SUBSET_SEED), fit=True)
            del ds
            x, last, y, valid = (fit[k] for k in ('x', 'last', 'y', 'valid'))
            if not a.limit and not valid.all():
                raise ValueError('Target mancanti nel fit rispetto allo snapshot A.5.2.')
            hist = fit_ridge(x[..., :len(H)], last, y, valid)
            bank = fit_oof(x[..., :len(H)], last, y, valid, fit['areas'], fit['ids'])
            weather = fit_ridge(x, last, y, valid)
            ck = {'schema': 'greenearthnet.ridge.v1', 'fit': fit['provenance'], 'limit': a.limit,
                  'debug': bool(a.limit), 'manifest_sha256': MANIFEST_SHA256, 'subset_seed': SUBSET_SEED,
                  'scaler': scaler.to_dict(), 'code_sha256': state['code']['code_sha256'],
                  'runner_sha256': state['runner_sha256'], 'history': hist, 'oof': bank, 'weather': weather}
            del fit, x, last, y, valid
        else:
            parent = json.loads((a.checkpoint.parent/'session.json').read_text(encoding='utf-8'))
            if parent.get('status') != 'completed' or parent.get('checkpoint_sha256') != sha256(a.checkpoint):
                raise ValueError('Sessione parent non completata o checkpoint alterato.')
            ck = json.loads(a.checkpoint.read_text(encoding='utf-8'))
            if (ck['schema'] != 'greenearthnet.ridge.v1' or ck['limit'] != a.limit
                    or ck['manifest_sha256'] != MANIFEST_SHA256 or ck['subset_seed'] != SUBSET_SEED
                    or ck['scaler'] != scaler.to_dict() or ck['code_sha256'] != state['code']['code_sha256']
                    or ck['runner_sha256'] != state['runner_sha256']):
                raise ValueError('Checkpoint Ridge: ricetta, codice o scaler non coincidono.')
            # Controllo degli ID del fit, senza ricalcolare feature, target o coefficienti.
            from src.Eval.contracts import dataset_provenance
            ds = GreenEarthNetDataset('train', scaler=scaler, climate_dropout_prob=0, weather_dropout_prob=0)
            check_partition(ds, manifest, 'fit')
            if dataset_provenance(sample_subset(ds, a.limit, SUBSET_SEED), fit=True) != ck['fit']:
                raise ValueError('Checkpoint Ridge: popolazione fit diversa.')
            del ds
        if ck['oof']['fit_ids_sha256'] != ck['fit']['ids_sha256']:
            raise ValueError('Banca OOF diversa dal fit.')
        write_json(out/'ridge.json', ck)
        state['checkpoint_sha256'] = sha256(out/'ridge.json')
        reports = []
        for split in ('train_val_s', 'train_val_t'):
            ds = GreenEarthNetDataset(split, scaler=scaler, climate_dropout_prob=0, weather_dropout_prob=0)
            sel, cal = split_fixed_validation(ds, manifest)
            del cal
            data = extract(sample_subset(sel, max(1,a.limit//4) if a.limit else 0, SUBSET_SEED))
            del ds, sel
            x, last, y, valid = (data[k] for k in ('x','last','y','valid'))
            for name, model, features, bank in (
                (NAMES[0], ck['history'], x[..., :len(H)], None),
                (NAMES[1], ck['history'], x[..., :len(H)], ck['oof']),
                (NAMES[2], ck['weather'], x, None)):
                p = predict_quantiles(model, features, last, bank)
                climate = np.asarray([CLIMATE_TO_IDX.get(c,0) for c in data['climate']])
                kind = 'point_only' if bank is None else 'probabilistic'
                metric_pred, metric_q = metric_inputs(p, kind)
                report = compute_all_metrics(y, metric_pred, target_valid=valid, last_clear_raw=last,
                                             climate_idx=climate, quantiles=metric_q)
                report['metadata'] = dict(model_name=name, split=split, n_samples=len(y),
                    run_id=out.name, inference_only=False, debug=bool(a.limit), device='cpu',
                    data=data['provenance'], baseline_fit=ck['fit'], scaler=ck['scaler'], code=state['code'],
                    manifest_sha256=MANIFEST_SHA256, checkpoint={'sha256':state['checkpoint_sha256']},
                    distribution='oof' if bank is not None else 'point_only', **metric_metadata(kind))
                report['predictions'] = dict(sample_ids=data['ids'], y_true=y, y_pred=p, target_valid=valid,
                    last_clear_raw=last, climate_idx=climate, area=data['areas'], lead_days=data['leads'])
                paths = save_evaluation_results(report, out, save_predictions=True)
                check_prediction(paths['predictions'], data['provenance'], report)
                report.pop('predictions')
                reports.append(report)
                print(name, split, 'MAE=', report['overall']['mae'], 'WIS=', report['overall'].get('wis', 'n/a'), flush=True)
        build_comparison_table(reports, save_csv_path=out/'comparison.csv')
        build_comparison_table(reports, section='macro_overall', save_csv_path=out/'comparison_macro.csv')
        state['status'] = 'completed'
        state['elapsed_sec'] = time.perf_counter()-t0
    except BaseException as e:
        state.update(status='failed', error=f'{type(e).__name__}: {e}')
        raise
    finally:
        write_json(out/'session.json', state)
    print('OK P.5.3: 6 report interni, nessun accesso a calibration/test per fit o metriche.', flush=True)


if __name__ == '__main__':
    main()
