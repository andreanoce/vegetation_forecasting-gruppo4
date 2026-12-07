"""Verifica in sola lettura una sessione V tramite predizioni congelate e tabelle."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.protocol import final_protocol as final
from src.core.artifacts import read_json, sha256
from src.core.validation import require
from src.config import CLIMATE_CLASSES, CLIMATE_TO_IDX
from src.evaluation.advanced_metrics import BOOT_REPS, BOOT_SEED, summarize
from src.evaluation.ridge import hash_ids
from src.evaluation.verification import compare_csv, replay_area_bootstrap

TABLES = ('metrics.csv', 'comparison.csv', 'area_stats.csv', 'paired_area_bootstrap.csv')
POPULATION_FIELDS = ('sample_ids', 'y_true', 'target_valid', 'last_clear_raw', 'area', 'climate_idx', 'lead_days')


def read_predictions(path):
    with np.load(path, allow_pickle=False) as archive:
        fields = {*POPULATION_FIELDS, 'y_pred'}
        require(set(archive.files) in (fields, fields | {'climate'})
                and len(set(archive.files)) == len(archive.files), f'{path.name}: campi diversi da quelli previsti.')
        population = {name: archive[name] for name in POPULATION_FIELDS}
        climate_idx = population['climate_idx']
        require(climate_idx.ndim == 1 and np.issubdtype(climate_idx.dtype, np.integer)
                and ((climate_idx >= 0) & (climate_idx < len(CLIMATE_CLASSES))).all(),
                f'{path.name}: indici clima non validi.')
        if 'climate' in archive.files:
            climate = archive['climate']
            require(climate.shape == climate_idx.shape and climate.dtype.kind == 'U'
                    and np.array_equal([CLIMATE_TO_IDX.get(name, 0) for name in climate], climate_idx),
                    f'{path.name}: codifica clima incoerente.')
        else:
            climate = np.asarray(CLIMATE_CLASSES)[climate_idx]
        population['climate'] = climate
        return population, archive['y_pred']


def verify(final_path, digest, run_dir, *, session_sha256=None):
    """Controlla hash, coppie, supporto e riproducibilità dei CSV dai soli NPZ esportati."""
    identity = final.protocol_identity(clean=False)
    final_path, freeze, _, _ = final.read_final(final_path, digest, current=identity, verify_sources=False)
    root = Path(run_dir).expanduser().resolve()
    require(root.parent == final_path.parent and root.name.startswith('official_attempt_')
            and root.name.removeprefix('official_attempt_').isdigit(), 'Sessione esterna al freeze finale.')
    session_path = final.external_file(root / 'session.json')
    require(session_path == root / 'session.json', 'Sessione tramite link.')
    session_digest = sha256(session_path)
    if session_sha256 is not None:
        require(session_digest == session_sha256, 'SHA-256 della sessione diverso.')
    session = read_json(session_path)
    require(session.get('schema') == final.OFFICIAL_SESSION_SCHEMA
            and session.get('status') == 'completed' and session.get('final_sha256') == digest
            and session.get('endpoints') == freeze['endpoints']
            and session.get('designated_endpoint') == freeze['designated_endpoint'],
            'Sessione ufficiale incompleta o diversa dal freeze.')
    final.check_frozen_metric_identity(session)
    pairs = [(split, name) for split in freeze['splits'] for name in freeze['endpoints']]
    required = set(TABLES) | {f'{name}_{split}_predictions.npz' for split, name in pairs}
    require(set(session['artifacts']) == required and set(session['data']) == set(freeze['splits']),
            'Manifest degli output ufficiali incompleto.')
    require({path.name for path in root.iterdir()} == required | {'session.json'},
            'File inattesi nella sessione ufficiale.')
    final.check_local(root, session['artifacts'])

    metrics, area_rows, intervals = [], [], []
    ids_seen = set()
    for split in freeze['splits']:
        populations = None
        stats = {}
        for name in freeze['endpoints']:
            filename = f'{name}_{split}_predictions.npz'
            pop, pred = read_predictions(root / filename)
            if populations is None:
                populations = pop
                ids = pop['sample_ids']
                count = final.OFFICIAL_COUNTS[split]
                declared = session['data'][split]
                require(ids.shape == (count,) and ids.dtype.kind == 'U' and all(ids)
                        and len(set(ids)) == count and not ids_seen.intersection(ids)
                        and len(pop['y_true']) == count
                        and declared.get('split') == split and declared.get('n_windows') == count
                        and declared.get('ids_sha256') == hash_ids(ids),
                        f'{split}: ID o provenienza non conformi.')
                ids_seen.update(ids)
            else:
                for key, value in pop.items():
                    numeric = np.issubdtype(value.dtype, np.number)
                    require(np.array_equal(value, populations[key], equal_nan=numeric),
                            f'{filename}: popolazione non appaiata ({key}).')
            kind = 'point_only' if name in final.POINT_ONLY else 'probabilistic'
            summary, by_area = summarize(pop['y_true'], pred, pop['target_valid'], pop['last_clear_raw'],
                                         pop['area'], pop['climate'], pop['lead_days'], kind)
            common = dict(model=name, split=split, kind=kind, debug=False, metric_schema=final.METRIC_SCHEMA)
            metrics.extend(dict(common, **row) for row in summary)
            area_rows.extend(dict(common, **row) for row in by_area)
            stats[name] = pd.DataFrame(by_area)
        for name in freeze['endpoints']:
            for reference, metric in (('persistence', 'mae'), ('persistence_prob', 'wis'), ('ridge_history_oof', 'wis')):
                if name == reference or (metric == 'wis' and name in final.POINT_ONLY):
                    continue
                interval = replay_area_bootstrap(stats[reference], stats[name], metric, reps=BOOT_REPS, seed=BOOT_SEED)
                intervals.append(dict(split=split, reference=reference, model=name,
                                      metric_schema=final.METRIC_SCHEMA, **interval))

    expected_metrics = pd.DataFrame(metrics)
    expected_comparison = expected_metrics.loc[expected_metrics['level'].eq('overall')]
    compare_csv(pd.read_csv(root / 'metrics.csv'), expected_metrics, 'Metriche ufficiali')
    compare_csv(pd.read_csv(root / 'comparison.csv'), expected_comparison, 'Confronto ufficiale')
    compare_csv(pd.read_csv(root / 'area_stats.csv'), pd.DataFrame(area_rows), 'Statistiche per area')
    compare_csv(pd.read_csv(root / 'paired_area_bootstrap.csv'), pd.DataFrame(intervals), 'Bootstrap ufficiale')
    final.check_local(root, session['artifacts'])
    require(sha256(session_path) == session_digest, 'Sessione modificata durante la verifica.')
    return session


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--session-sha256')
    args = parser.parse_args()
    verify(args.manifest, args.sha256, args.run_dir, session_sha256=args.session_sha256)
    print('Output ufficiali verificati dalle evidenze congelate.')


if __name__ == '__main__':
    main()
