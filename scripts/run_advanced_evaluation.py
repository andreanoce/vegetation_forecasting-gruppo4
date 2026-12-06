"""P.5.4: postprocessa sessioni P.5.2/P.5.3 appaiate, senza training o forward."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd

from Modelli.pipeline import (MODELS, INTERNAL, BASELINES, read_json, write_json,
                              require, sha256, check_prediction, output_path)
from src.Eval.advanced_metrics import summarize, paired_area_bootstrap, BOOT_SEED, BOOT_REPS

from src.Eval.report_schema import METRIC_SCHEMA, POINT_ONLY_NAMES, effective_mask

POINT_ONLY = POINT_ONLY_NAMES
RIDGE_NAMES = ('ridge_history_point', 'ridge_history_oof', 'ridge_weather_future_point')
SCHEMA = 'greenearthnet.advanced_evaluation.v2'
TABLES = ('metrics.csv', 'area_stats.csv', 'paired_area_bootstrap.csv', 'comparison_equal_split.csv', 'population.csv')


def population_from_dataset(dataset):
    """Ricostruzione indipendente di ID, target, anchor e lead fisico dalle finestre Foundation."""
    from src.Eval.contracts import dataset_indices, dataset_provenance
    from src.config import CLIMATE_TO_IDX
    root, ids = dataset_indices(dataset)
    require(root.split in INTERNAL, 'P.5.4: solo selection interne.')
    y, masks, last, days, areas, climates, names = [], [], [], [], [], [], []
    for i in ids:
        w = root._windows[i]
        require(w.has_target, 'Selection senza etichette.')
        mask = ~w.target_mask
        masks.append(mask); y.append(np.where(mask, w.target, 0).astype(np.float32))
        vi = w.history[:, 18:21]; observed = ~w.history_mask[:, 18:21] & np.isfinite(vi)
        last.append([vi[observed[:, j], j][-1] if observed[:, j].any() else np.nan for j in range(3)])
        lead = (w.target_dates - w.history_dates[-1]).astype('timedelta64[D]').astype(np.int64)
        require(np.array_equal(lead, w.positions + 1), 'Timestamp e posizioni target non coerenti.')
        days.append(lead); areas.append(str(root.area[i])); climates.append(str(root.climate[i])); names.append(root.sample_ids[i])
    return dict(ids=np.asarray(names), y=np.asarray(y), valid=np.asarray(masks), last=np.asarray(last, dtype=np.float32),
                days=np.asarray(days), area=np.asarray(areas), climate=np.asarray(climates),
                climate_idx=np.asarray([CLIMATE_TO_IDX.get(c, 0) for c in climates]), provenance=dataset_provenance(dataset))


def load_populations(scaler_path, limit):
    from Modelli.pipeline import prepare_scaler
    from Modelli.experiment_manifest import split_fixed_validation, SUBSET_SEED
    from Modelli.advanced_protocol import sample_subset
    from src.Prep.dataset import GreenEarthNetDataset
    scaler, manifest = prepare_scaler(scaler_path)
    out = {}
    for split in INTERNAL:
        ds = GreenEarthNetDataset(split, scaler=scaler, climate_dropout_prob=0, weather_dropout_prob=0)
        sel, cal = split_fixed_validation(ds, manifest)
        del cal
        out[split] = population_from_dataset(sample_subset(sel, max(1, limit//4) if limit else 0, SUBSET_SEED))
        del ds, sel
    return scaler.to_dict(), out


def same_array(a, b, message, *, equal_nan=False):
    require(np.array_equal(a, b, equal_nan=equal_nan), message)


def verify_record(folder, name, split, population, scaler, source_code, checkpoint_sha, fit, *, ridge=False, allow_legacy=True):
    """Verifica il report storico, non richiede il code hash del postprocessore corrente."""
    prefix = folder/f'{name}_{split}'
    report_path = Path(str(prefix)+'_metrics.json'); npz_path = Path(str(prefix)+'_predictions.npz')
    # Hash prima e dopo la lettura: non usare una sorgente modificata durante l'analisi.
    inputs = {str(p.resolve()): sha256(p) for p in (report_path, npz_path)}
    report = read_json(report_path); meta = report['metadata']
    require(meta['model_name'] == name and meta['split'] == split and not meta['inference_only']
            and meta['data'] == population['provenance'] and meta['scaler'] == scaler
            and meta['code']['code_sha256'] == source_code, 'Provenienza report non coerente.')
    if ridge or name not in BASELINES:
        require(meta['checkpoint']['sha256'] == checkpoint_sha, 'Report legato a checkpoint diverso.')
    if ridge or name == 'persistence_prob':
        require(meta['baseline_fit'] == fit, 'Baseline stimata su fit diverso.')
    if ridge:
        require(meta['distribution'] == ('point_only' if name in POINT_ONLY else 'oof'), 'Distribuzione Ridge non coerente.')
    ids, y, mask, pred = check_prediction(npz_path, population['provenance'], report, allow_legacy=allow_legacy)
    if meta.get('metric_schema') is not None:
        require(meta.get('forecast_kind') == ('point_only' if name in POINT_ONLY else 'probabilistic'),
                'Tipo forecast non coerente.')
    if name in POINT_ONLY:
        require(np.array_equal(pred[...,0], pred[...,-1]), 'Point-only non degenere.')
    same_array(ids, population['ids'], 'ID diversi dalla selection canonica.')
    same_array(mask, population['valid'], 'Maschere diverse dalla selection canonica.')
    same_array(y, population['y'], 'Target diversi dalla selection canonica.', equal_nan=True)
    with np.load(npz_path, allow_pickle=False) as z:
        last_key = 'last_clear_raw' if ridge else 'last_clear_target_raw'
        same_array(z[last_key], population['last'], 'Anchor diversi dalla selection canonica.', equal_nan=True)
        same_array(z['climate_idx'], population['climate_idx'], 'Clima non appaiato.')
        if ridge:
            same_array(z['area'], population['area'], 'Area Ridge non appaiata.')
            same_array(z['lead_days'], population['days'], 'Lead Ridge non appaiati.')
    for p, digest in inputs.items():
        require(sha256(p) == digest, 'Sorgente cambiata durante la verifica.')
    return pred, report, inputs


def source_sessions(neural, ridge):
    """Accetta due sessioni completate, con manifest/scaler identici e stessa ricetta di subset."""
    from Modelli.experiment_manifest import MANIFEST_SHA256, SUBSET_SEED
    from Modelli.pipeline import load_fixed_checkpoint
    from scripts.verify_ridge import verify as verify_ridge
    neural, ridge = Path(neural).resolve(), Path(ridge).resolve()
    require(neural != ridge, 'Specificare due sessioni distinte.')
    ns = read_json(neural/'session.json')
    require(ns['schema'] == 'greenearthnet.integration_session.v1' and ns['status'] == 'completed'
            and ns['scope'] == 'internal_only' and ns['manifest_sha256'] == MANIFEST_SHA256,
            'Sessione neurale non completata o non interna.')
    require(sha256(neural/'scaler.json') == ns['scaler_sha256'], 'Scaler neurale alterato.')
    require(read_json(ridge/'session.json').get('scope') == 'internal_only', 'Sessione Ridge non interna.')
    rs, rc, _ = verify_ridge(ridge)
    require(rs['scope'] == 'internal_only' and ns['debug'] == rs['debug']
            and read_json(neural/'scaler.json') == rc['scaler'], 'Sessioni diverse per scope, debug o scaler.')
    require(set(ns['runs']) == set(MODELS), 'Per P.5.4 servono entrambe le architetture P.5.2.')
    require(ns['comparison_rows'] == 2*(len(MODELS)+len(BASELINES)), 'Sessione neurale incompleta.')
    inputs = {str(p.resolve()): sha256(p) for folder in (neural, ridge) for p in (folder/'session.json', folder/'scaler.json')}
    for p in (ridge/'ridge.json', ridge/'split_manifest.json', ridge/'comparison.csv', ridge/'comparison_macro.csv'):
        inputs[str(p)] = sha256(p)
    cks = {}
    for model in MODELS:
        folder = neural/model; ckpath = folder/'best.pt'
        rec = ns['runs'][model]; ck = load_fixed_checkpoint(ckpath)
        require(rec['status'] == 'verified' and sha256(ckpath) == rec['checkpoint_sha256']
                and ck['name'] == model and ck['args']['limit'] == rc['limit'] and ck['debug'] == rs['debug']
                and ck['code']['code_sha256'] == ns['code']['code_sha256']
                and ck['provenance']['train'] == rc['fit'] and ck['scaler'] == rc['scaler'], 'Provenienza neurale diversa dalla Ridge.')
        require(ck['provenance']['experiment_manifest'] == {'sha256': MANIFEST_SHA256, 'subset_seed': SUBSET_SEED}
                and sha256(folder/'split_manifest.json') == MANIFEST_SHA256
                and read_json(folder/'scaler.json') == ck['scaler']
                and read_json(folder/'persistence_prob.json')['fit_provenance'] == rc['fit'], 'Artefatti neurali incoerenti.')
        require(read_json(folder/'calibration_reserved.json') == ck['provenance']['calibration_reserved'], 'Reservation neurale diversa.')
        for path in (ckpath, folder/'split_manifest.json', folder/'scaler.json', folder/'persistence_prob.json', folder/'calibration_reserved.json'):
            inputs[str(path.resolve())] = sha256(path)
        cks[model] = ck
    require(cks[MODELS[0]]['provenance'] == cks[MODELS[1]]['provenance'], 'Provenienze neurali non appaiate.')
    for key in ('seed','limit','epochs','batch','val_batch','num_workers','device','lr','wd','dropout'):
        require(cks[MODELS[0]]['args'][key] == cks[MODELS[1]]['args'][key], f'Ricette neurali diverse: {key}')
    return ns, rs, rc, cks, inputs


def equal_split_rows(metrics):
    """Media equa dei due split, non il pooled con peso implicito della selection_t."""
    out = []
    for model in sorted({r['model'] for r in metrics}):
        r = [m for m in metrics if m['model'] == model and m['level'] == 'overall']
        by = {v['split']: v for v in r}
        require(len(r) == 2 and set(by) == set(INTERNAL), 'Mancano i due split per il confronto.')
        s, t = (by[k] for k in INTERNAL)
        require(s['kind'] == t['kind'], 'Tipo di forecast incoerente.')
        out.append(dict(model=model, kind=s['kind'], debug=s['debug'], n_valid_s=s['n_valid'], n_valid_t=t['n_valid'],
                        mae_s=s['mae'], mae_t=t['mae'], mae_equal_split=(s['mae']+t['mae'])/2,
                        wis_s=s['wis'], wis_t=t['wis'], wis_equal_split=(s['wis']+t['wis'])/2))
    return out


def build_tables(records, populations, debug):
    rows, area_rows, bootstrap, pop_rows = [], [], [], []
    stats = {}
    for split in INTERNAL:
        p = populations[split]
        effective = effective_mask(p['y'], p['valid'])
        for i, sid in enumerate(p['ids']):
            pop_rows.append(dict(split=split, sample_id=sid, area=p['area'][i], climate=p['climate'][i],
                                 lead_1=int(p['days'][i,0]), lead_2=int(p['days'][i,1]), lead_3=int(p['days'][i,2]),
                                 n_valid=int(effective[i].sum()), n_declared_valid=int(p['valid'][i].sum())))
        for name in sorted(n for (s,n) in records if s == split):
            kind = 'point_only' if name in POINT_ONLY else 'probabilistic'
            pred = records[(split,name)]
            m, a = summarize(p['y'], pred, p['valid'], p['last'], p['area'], p['climate'], p['days'], kind)
            common = dict(split=split, model=name, kind=kind, debug=debug)
            rows.extend(dict(common, **v) for v in m)
            area_rows.extend(dict(common, **v) for v in a)
            stats[(split,name)] = a
        names = sorted(n for s,n in stats if s == split)
        pairs = [('persistence', n, 'mae') for n in names if n != 'persistence']
        pairs += [('persistence_prob', n, 'wis') for n in names if n not in POINT_ONLY and n != 'persistence_prob']
        pairs += [('ridge_history_oof', n, 'wis') for n in names if n in MODELS]
        for ref, name, metric in pairs:
            b = paired_area_bootstrap(stats[(split,ref)], stats[(split,name)], metric)
            bootstrap.append(dict(split=split, reference=ref, model=name, debug=debug, **b))
    tables = dict(zip(TABLES, (rows, area_rows, bootstrap, equal_split_rows(rows), pop_rows)))
    return {name: [dict(row, metric_schema=METRIC_SCHEMA) for row in values]
            for name, values in tables.items()}


def execute(neural, ridge, out):
    from src.config import DATA_DIR
    from Modelli.training import code_identity
    from Modelli.experiment_manifest import MANIFEST_SHA256, SUBSET_SEED
    neural, ridge = Path(neural).resolve(), Path(ridge).resolve()
    out = output_path(out, DATA_DIR)
    for src in (neural,ridge):
        require(not (out.is_relative_to(src) or src.is_relative_to(out)), 'Output sovrapposto a una sessione sorgente.')
    out.mkdir(parents=True, exist_ok=False)
    state = dict(schema=SCHEMA, metric_schema=METRIC_SCHEMA, status='running', scope='internal_only', code=code_identity(),
                 runner_sha256=sha256(Path(__file__)), manifest_sha256=MANIFEST_SHA256,
                 subset_seed=SUBSET_SEED, bootstrap_seed=BOOT_SEED, bootstrap_reps=BOOT_REPS)
    write_json(out/'session.json', state)
    start = time.perf_counter()
    try:
        ns, rs, rc, cks, inputs = source_sessions(neural, ridge)
        scaler, populations = load_populations(neural/'scaler.json', rc['limit'])
        require(scaler == rc['scaler'], 'Scaler ricostruito diverso.')
        records = {}
        for split, population in populations.items():
            for model, ck in cks.items():
                require(population['provenance'] == ck['provenance']['validation'][split], 'Selection del checkpoint diversa.')
                for name in (model, *BASELINES):
                    pred, report, hashes = verify_record(neural/model, name, split, population, scaler,
                        ck['code']['code_sha256'], ns['runs'][model]['checkpoint_sha256'], rc['fit'])
                    require(report['metadata']['device'] == ns['runs'][model]['backend'], 'Backend report diverso.')
                    inputs.update(hashes)
                    key = (split,name)
                    if key in records:
                        same_array(pred, records[key], 'Baseline duplicata con predizioni diverse.')
                    else:
                        records[key] = pred
            for name in RIDGE_NAMES:
                pred, report, hashes = verify_record(ridge, name, split, population, scaler,
                    rc['code_sha256'], rs['checkpoint_sha256'], rc['fit'], ridge=True)
                records[(split,name)] = pred; inputs.update(hashes)
        require(len(records) == 14, 'Attesi 7 forecast distinti per ciascuna selection.')
        tables = build_tables(records, populations, rs['debug'])
        for path, digest in inputs.items():
            require(sha256(path) == digest, 'Sorgente modificata durante l\'analisi.')
        for file, rows in tables.items():
            pd.DataFrame(rows).to_csv(out/file, index=False)
        state.update(status='completed', debug=rs['debug'], limit=rc['limit'], scaler_sha256=ns['scaler_sha256'],
                     fit=rc['fit'], selection={s:p['provenance'] for s,p in populations.items()},
                     source_code={'neural':ns['code'], 'ridge':rs['code']}, inputs=inputs,
                     outputs={file:{'sha256':sha256(out/file),'rows':len(rows)} for file,rows in tables.items()},
                     elapsed_sec=time.perf_counter()-start)
    except BaseException as e:
        state.update(status='failed', error=f'{type(e).__name__}: {e}')
        raise
    finally:
        write_json(out/'session.json', state)
    print('OK P.5.4: 14 report appaiati, lead/area, macro e bootstrap; nessun training o evaluation ufficiale.')
    print(pd.read_csv(out/'comparison_equal_split.csv').to_string(index=False))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--neural-run', type=Path, required=True)
    p.add_argument('--ridge-run', type=Path, required=True)
    p.add_argument('--run-dir', type=Path, required=True)
    return p.parse_args(argv)


if __name__ == '__main__':
    a = parse_args(); execute(a.neural_run, a.ridge_run, a.run_dir)
