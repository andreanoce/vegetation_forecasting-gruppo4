from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from src.modeling.registry import HISTORICAL_MODELS as MODELS
from src.protocol.inputs import INTERNAL
from src.core.artifacts import read_json, sha256
from src.core.validation import require
from src.protocol.final_protocol import external_file
from src.evaluation.verification import compare_csv, replay_area_bootstrap
from src.evaluation.advanced_sessions import SCHEMA, TABLES, POINT_ONLY
from src.evaluation.advanced_metrics import PROB_KEYS
from src.evaluation.report_schema import METRIC_SCHEMA, WINDOW_COUNT_FIELDS, WINDOW_COUNTS_SCHEMA


def verify(root):
    """Verifica una sessione di valutazione avanzata."""
    root = Path(root).resolve()
    s = read_json(root/'session.json')
    legacy = s.get('schema') == 'greenearthnet.advanced_evaluation.v1' and 'metric_schema' not in s
    require((legacy or (s.get('schema') == SCHEMA and s.get('metric_schema') == METRIC_SCHEMA))
            and s['status'] == 'completed' and s['scope'] == 'internal_only', 'Schema/sessione non conforme.')
    counts_schema = s.get('window_counts_schema')
    require(counts_schema is None or (not legacy and counts_schema == WINDOW_COUNTS_SCHEMA),
            'Schema dei conteggi delle finestre non conforme.')
    require(set(s['outputs']) == set(TABLES), 'Tabelle mancanti o inattese.')
    for path, digest in s['inputs'].items():
        source = external_file(path)
        require(str(source) == path and sha256(source) == digest, f'Sorgente modificata: {path}')
    tables = {}
    for file, info in s['outputs'].items():
        require(sha256(root/file) == info['sha256'], f'Tabella alterata: {file}')
        require((root/file).resolve() == root/file, f'Tabella tramite link: {file}')
        tables[file] = pd.read_csv(root/file)
        require(len(tables[file]) == info['rows'], f'Numero di righe diverso: {file}')
    m,a,b,c,p = (tables[file] for file in TABLES)
    require(set(m.split) == set(INTERNAL) and len(c) == 7 and len(b) == 11*len(INTERNAL), 'Confronto incompleto.')
    overall = m[m.level == 'overall']
    require(len(overall) == 7*len(INTERNAL) and not overall.duplicated(['split','model']).any(), 'Report overall incompleti.')
    require(not p.duplicated(['split','sample_id']).any(), 'Popolazione con ID duplicati.')
    if not legacy:
        require(all('metric_schema' in table and (table.metric_schema == METRIC_SCHEMA).all()
                    for table in tables.values()), 'Schema CSV non coerente.')
        require('n_declared_valid' in p and (p.n_valid >= 0).all() and
                (p.n_valid <= p.n_declared_valid).all() and (p.n_declared_valid <= 9).all(),
                'Supporto raw/dichiarato incoerente.')
        require('n_items' in m and (m.n_items == m.n_valid).all(), 'Conteggi E.3.2 incoerenti.')
        require(PROB_KEYS <= set(m.columns) and 'crps_quantile_approx' not in m.columns, 'Schema tabella metriche incoerente.')
    if counts_schema is not None:
        for table in (m, a, c):
            require(set(WINDOW_COUNT_FIELDS) | {'window_counts_schema'} <= set(table.columns)
                    and (table.window_counts_schema == counts_schema).all(),
                    'Campi dei conteggi delle finestre mancanti o incoerenti.')
            population = table.n_windows_population
            evaluated = table.n_windows_evaluated
            require(((population % 1 == 0) & (evaluated % 1 == 0)
                    & (population >= evaluated) & (evaluated >= 0)
                    & (evaluated <= table.n_valid)
                    & ((evaluated == 0) == (table.n_valid == 0))).all(),
                    'Conteggi delle finestre incoerenti.')
        require((m.n_windows == m.n_windows_evaluated).all()
                and (a.n_windows == a.n_windows_evaluated).all(), 'Conteggio storico incoerente.')
    else:
        require(not any(set(WINDOW_COUNT_FIELDS) & set(table.columns) for table in (m, a, c)),
                'Conteggi espliciti senza schema.')
    for split in INTERNAL:
        pop = p[p.split == split]
        digest = hashlib.sha256(''.join(i+'\n' for i in pop.sample_id).encode()).hexdigest()
        expected = s['selection'][split]
        require(len(pop) == expected['n_windows'] and digest == expected['ids_sha256'], 'ID della popolazione diversi dalla selection.')
        require((pop.lead_1 > 0).all() and (pop.lead_2 > pop.lead_1).all() and (pop.lead_3 > pop.lead_2).all(), 'Lead non coerenti.')
    for row in overall.itertuples():
        q = m[(m.split == row.split) & (m.model == row.model)]
        z = a[(a.split == row.split) & (a.model == row.model)]
        pop = p[p.split == row.split]
        require(int(pop.n_valid.sum()) == row.n_valid and int(z.n_valid.sum()) == row.n_valid, 'Supporto area/pop non coerente.')
        for level in ('by_area','by_lead','by_lead_and_target','by_target','by_step','by_step_and_target','by_climate'):
            require(int(q[q.level == level].n_valid.sum()) == row.n_valid, f'Partizione non esaustiva: {level}')
        require(np.isclose(z.sum_abs.sum()/row.n_valid, row.mae, rtol=1e-10, atol=1e-12), 'MAE pooled non coerente.')
        for level, source in (('macro_area','by_area'),('macro_index','by_target')):
            macro = q[q.level == level]
            require(len(macro) == 1 and np.isclose(macro.mae.iloc[0], q[q.level == source].mae.mean(), rtol=1e-10, atol=1e-12), 'Macro MAE non coerente.')
        if row.model in POINT_ONLY:
            keys = ('wis','picp','mpiw') if legacy else tuple(sorted(PROB_KEYS))
            require(q[list(keys)].isna().all().all(), 'Intervalli point-only interpretati come probabilistici.')
            if not legacy:
                require(z.sum_wis.isna().all(), 'Statistiche WIS point-only non valide.')
        else:
            require(np.isclose(z.sum_wis.sum()/row.n_valid, row.wis, rtol=1e-10, atol=1e-12), 'WIS pooled non coerente.')
            v = q[q.n_valid > 0]
            require(np.allclose(v.picp+v.below_q10+v.above_q90, 1, atol=1e-12), 'Code/coverage incoerenti.')
        cc = c[c.model == row.model].iloc[0]
        if counts_schema is not None:
            for field, expected in (('n_windows_population', len(pop)),
                                    ('n_windows_evaluated', int((pop.n_valid > 0).sum()))):
                require(getattr(row, field) == cc[field] == expected
                        and z[field].sum() == expected, 'Finestre overall/area/confronto non coerenti.')
            support = pop.groupby('area').n_valid.agg(population='size', evaluated=lambda values: (values > 0).sum())
            require(not z.area.duplicated().any() and set(z.area) == set(support.index),
                    'Aree diverse dalla popolazione.')
            for area in z.itertuples():
                require(area.n_windows_population == support.loc[area.area, 'population']
                        and area.n_windows_evaluated == support.loc[area.area, 'evaluated'],
                        'Conteggi per area non coerenti con la popolazione.')
        require(np.isclose(cc['mae'],row.mae,rtol=1e-10,atol=1e-12)
                and np.isclose(cc['wis'],row.wis,rtol=1e-10,atol=1e-12,equal_nan=True), 'Confronto pooled non coerente.')
        if row.model in POINT_ONLY:
            require(np.isnan(cc['wis']),'WIS point-only non escluso.')
    expected_bootstrap = []
    for split in INTERNAL:
        names = sorted(overall[overall.split == split].model)
        pairs = [('persistence', name, 'mae') for name in names if name != 'persistence']
        pairs.extend(('persistence_prob', name, 'wis') for name in names
                     if name not in POINT_ONLY and name != 'persistence_prob')
        pairs.extend(('ridge_history_oof', name, 'wis') for name in names if name in MODELS)
        areas = a[a.split == split]
        for ref, name, metric in pairs:
            interval = replay_area_bootstrap(areas[areas.model == ref], areas[areas.model == name], metric,
                                             reps=s['bootstrap_reps'], seed=s['bootstrap_seed'])
            row = dict(split=split, reference=ref, model=name, debug=bool(overall.debug.iloc[0]), **interval)
            if not legacy:
                row['metric_schema'] = METRIC_SCHEMA
            expected_bootstrap.append(row)
    compare_csv(b, pd.DataFrame(expected_bootstrap), 'Bootstrap advanced evaluation')
    print('OK: report, supporti/lead/area, macro, confronti bootstrap e hash verificati.')
    return s


def main():
    """Legge gli argomenti e avvia la verifica."""
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--repeat',type=Path)
    a=p.parse_args();s=verify(a.run_dir)
    if a.repeat:
        t=verify(a.repeat)
        require(s['inputs']==t['inputs'] and s['selection']==t['selection'] and s['fit']==t['fit']
                and s['runner_sha256']==t['runner_sha256'] and s['outputs']==t['outputs'], 'Ripetizione non identica.')
        print('OK: tutte le tabelle identiche byte per byte nella ripetizione.')
    print('VALIDAZIONE P.5.4: solo selection interne; risultati descrittivi.')

if __name__=='__main__':main()
