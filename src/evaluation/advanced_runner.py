from __future__ import annotations

from pathlib import Path
import time

import pandas as pd

from src.evaluation.advanced_sessions import (
    POINT_ONLY, SCHEMA, TABLES, load_populations, population_from_dataset, same_array, verify_record,
)
from src.evaluation.artifact_validation import check_prediction
from src.evaluation.endpoints import PERSISTENCE_BASELINES as BASELINES, RIDGE_NAMES
from src.modeling.registry import HISTORICAL_MODELS as MODELS
from src.protocol.inputs import INTERNAL
from src.core.artifacts import read_json, sha256, write_json
from src.core.paths import output_path, paths_overlap
from src.core.validation import require
from src.evaluation.advanced_metrics import summarize, paired_area_bootstrap, BOOT_SEED, BOOT_REPS

from src.evaluation.report_schema import METRIC_SCHEMA, WINDOW_COUNT_FIELDS, WINDOW_COUNTS_SCHEMA, effective_mask


def source_sessions(neural, ridge):
    """Controlla che le sessioni neurale e Ridge siano complete e compatibili."""
    from src.protocol.experiment_manifest import MANIFEST_SHA256, SUBSET_SEED
    from src.modeling.checkpoints import load_fixed_checkpoint
    from src.evaluation.ridge_verification import verify as verify_ridge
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
    require(ns['comparison_rows'] == len(INTERNAL)*(len(MODELS)+len(BASELINES)), 'Sessione neurale incompleta.')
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


def validation_rows(metrics):
    """Una riga di confronto per modello sulla selection interna."""
    out = []
    for model in sorted({r['model'] for r in metrics}):
        r = [m for m in metrics if m['model'] == model and m['level'] == 'overall']
        require(len(r) == len(INTERNAL) and {v['split'] for v in r} == set(INTERNAL), 'Manca la validation per il confronto.')
        v = r[0]
        counts = {field: v[field] for field in WINDOW_COUNT_FIELDS if field in v}
        out.append(dict(model=model, kind=v['kind'], debug=v['debug'], n_valid=v['n_valid'],
                        mae=v['mae'], wis=v['wis'], **counts))
    return out


def build_tables(records, populations, debug, *, include_window_counts=False):
    """Costruisce le tabelle di metriche, aree, bootstrap e popolazioni."""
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
            m, a = summarize(p['y'], pred, p['valid'], p['last'], p['area'], p['climate'], p['days'], kind,
                             include_window_counts=include_window_counts)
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
    tables = dict(zip(TABLES, (rows, area_rows, bootstrap, validation_rows(rows), pop_rows)))
    return {name: [dict(row, metric_schema=METRIC_SCHEMA, **(
        {"window_counts_schema": WINDOW_COUNTS_SCHEMA} if include_window_counts and WINDOW_COUNT_FIELDS[0] in row else {}
    )) for row in values] for name, values in tables.items()}


def execute(neural, ridge, out):
    """Esegue la valutazione avanzata e salva tabelle e sessione."""
    from src.config import DATA_DIR
    from src.core.identity import code_identity
    from src.protocol.experiment_manifest import MANIFEST_SHA256, SUBSET_SEED
    neural, ridge = Path(neural).resolve(), Path(ridge).resolve()
    out = output_path(out, DATA_DIR)
    for src in (neural,ridge):
        require(not paths_overlap(out, src), 'Output sovrapposto a una sessione sorgente.')
    out.mkdir(parents=True, exist_ok=False)
    state = dict(schema=SCHEMA, metric_schema=METRIC_SCHEMA, status='running', scope='internal_only', code=code_identity(),
                 runner_sha256=sha256(Path(__file__)), manifest_sha256=MANIFEST_SHA256,
                 subset_seed=SUBSET_SEED, bootstrap_seed=BOOT_SEED, bootstrap_reps=BOOT_REPS,
                 window_counts_schema=WINDOW_COUNTS_SCHEMA)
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
        require(len(records) == 7*len(INTERNAL), 'Attesi 7 forecast distinti per la selection.')
        tables = build_tables(records, populations, rs['debug'], include_window_counts=True)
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
    print(pd.read_csv(out/'comparison_validation.csv').to_string(index=False))
