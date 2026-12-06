"""Verifica tabelle, supporti, hash e riproducibilita' del postprocessing P.5.4."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from Modelli.pipeline import read_json, require, sha256, INTERNAL
from scripts.run_advanced_evaluation import SCHEMA, TABLES, POINT_ONLY
from src.Eval.advanced_metrics import PROB_KEYS
from src.Eval.report_schema import METRIC_SCHEMA


def verify(root):
    root = Path(root).resolve()
    s = read_json(root/'session.json')
    legacy = s.get('schema') == 'greenearthnet.advanced_evaluation.v1' and 'metric_schema' not in s
    require((legacy or (s.get('schema') == SCHEMA and s.get('metric_schema') == METRIC_SCHEMA))
            and s['status'] == 'completed' and s['scope'] == 'internal_only', 'Schema/sessione non conforme.')
    require(set(s['outputs']) == set(TABLES), 'Tabelle mancanti o inattese.')
    for path, digest in s['inputs'].items():
        require(sha256(path) == digest, f'Sorgente modificata: {path}')
    tables = {}
    for file, info in s['outputs'].items():
        require(sha256(root/file) == info['sha256'], f'Tabella alterata: {file}')
        tables[file] = pd.read_csv(root/file)
        require(len(tables[file]) == info['rows'], f'Numero di righe diverso: {file}')
    m,a,b,c,p = (tables[file] for file in TABLES)
    require(set(m.split) == set(INTERNAL) and len(c) == 7 and len(b) == 22, 'Confronto incompleto.')
    overall = m[m.level == 'overall']
    require(len(overall) == 14 and not overall.duplicated(['split','model']).any(), 'Report overall incompleti.')
    require(not p.duplicated(['split','sample_id']).any(), 'Popolazione con ID duplicati.')
    if not legacy:
        require(all('metric_schema' in table and (table.metric_schema == METRIC_SCHEMA).all()
                    for table in tables.values()), 'Schema CSV non coerente.')
        require('n_declared_valid' in p and (p.n_valid >= 0).all() and
                (p.n_valid <= p.n_declared_valid).all() and (p.n_declared_valid <= 9).all(),
                'Supporto raw/dichiarato incoerente.')
        require('n_items' in m and (m.n_items == m.n_valid).all(), 'Conteggi E.3.2 incoerenti.')
        require(PROB_KEYS <= set(m.columns) and 'crps_quantile_approx' not in m.columns, 'Schema tabella metriche incoerente.')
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
        key = 's' if row.split.endswith('_s') else 't'
        require(np.isclose(cc[f'mae_{key}'],row.mae,rtol=1e-10,atol=1e-12)
                and np.isclose(cc[f'wis_{key}'],row.wis,rtol=1e-10,atol=1e-12,equal_nan=True), 'Confronto pooled non coerente.')
    for r in c.itertuples():
        require(np.isclose(r.mae_equal_split,(r.mae_s+r.mae_t)/2,rtol=1e-10,atol=1e-12), 'Media equa MAE diversa.')
        if r.model in POINT_ONLY:
            require(np.isnan(r.wis_equal_split),'WIS point-only non escluso.')
        else:
            require(np.isclose(r.wis_equal_split,(r.wis_s+r.wis_t)/2,rtol=1e-10,atol=1e-12), 'Media equa WIS diversa.')
    for r in b.itertuples():
        require(r.metric in ('mae','wis') and r.n_areas >= 1 and r.bootstrap_seed == s['bootstrap_seed'] and r.bootstrap_reps == s['bootstrap_reps'], 'Bootstrap incoerente.')
        if r.metric == 'wis':
            require(r.reference not in POINT_ONLY and r.model not in POINT_ONLY, 'Bootstrap WIS point-only.')
        ref = overall[(overall.split == r.split)&(overall.model == r.reference)].iloc[0]
        cand = overall[(overall.split == r.split)&(overall.model == r.model)].iloc[0]
        require(np.isclose(r.reference_score, ref[r.metric], rtol=1e-10, atol=1e-12)
                and np.isclose(r.candidate_score, cand[r.metric], rtol=1e-10, atol=1e-12), 'Score bootstrap non appaiato.')
    print('OK: 14 report, supporti/lead/area, macro, 22 confronti bootstrap e hash verificati.')
    return s


def main():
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
