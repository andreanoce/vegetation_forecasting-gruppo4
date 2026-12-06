"""Manifest congelato dello split interno, costruito solo dai metadati JSON del train ufficiale.

Aree crop >= 60% (configs/train_tiles_crop60.txt, elenco dei docenti) e validation interna
temporale (~20% delle finestre filtrate), divisa a meta' in selection e calibration (src.Prep.splitting).
Non apre array, target, ID/OOD o future_noise.

    python -m scripts.build_experiment_manifest --data DATA --out configs/split_manifest.json
    python -m scripts.build_experiment_manifest --data DATA --verify configs/split_manifest.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path

from src.Prep.splitting import PARTITIONS, SplitPolicy

FOLDER = 'train_multi_output_clear_sky'
ROLES = ('fit', 'selection', 'calibration', 'excluded')


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def metadata(data):
    if data.is_file():
        with zipfile.ZipFile(data) as z:
            prefix = f'PROJECT/DATA/{FOLDER}/'
            names = sorted(n for n in z.namelist()
                           if n.startswith(prefix) and n.endswith('.json') and n[:-5] + '.npz' in z.namelist())
            for name in names:
                yield Path(name).stem, json.loads(z.read(name))
    else:
        root = data if data.name == FOLDER else data / FOLDER
        for path in sorted(root.glob('*.npz')):
            yield path.stem, json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))


def rows(data, policy):
    result = []
    assignment, fit, meta_hash = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
    seen_areas = set()
    for area, meta in metadata(data):
        check(str(meta['area']) == area, f'Area errata: {area}')
        seen_areas.add(f'{area}.npz')
        for i, r in enumerate(meta['metadata_records']):
            h, e = str(r['history_start'])[:10], str(r['future_end'])[:10]
            check(str(r['area']) == area and h < e, f'Metadati errati: {area}:{i}')
            pos = f'{area}.npz:{i}'
            part = policy.classify(f'{area}.npz', i, h, e)
            row = {'part': part, 'area': area, 'climate': str(r['climate']), 'pos': pos, 'csv': str(r['csv']),
                   'start': h, 'origin': str(r['history_end'])[:10],
                   'first_target': str(r['future_start'])[:10], 'end': e}
            assignment.update(f'{pos}:{part}\n'.encode())
            if part == 'fit':
                fit.update(f'{pos}:fit\n'.encode())
            meta_hash.update((json.dumps(row, sort_keys=True, separators=(',', ':')) + '\n').encode())
            result.append(row)
    check(policy.train_areas <= seen_areas,
          f'Aree di training mancanti: {sorted(policy.train_areas - seen_areas)}')
    check(len({r['pos'] for r in result}) == len(result), 'ID duplicati')
    return result, assignment.hexdigest(), fit.hexdigest(), meta_hash.hexdigest()


def describe(rs):
    ids = [f'{FOLDER}/{r["pos"]}' for r in rs]
    return {'areas': sorted({r['area'] for r in rs}), 'n_windows': len(rs),
            'n_csv_groups': len({(r['area'], r['csv']) for r in rs}),
            'ids_sha256': hashlib.sha256(''.join(i + '\n' for i in ids).encode()).hexdigest(),
            'climate_windows': dict(sorted(Counter(r['climate'] for r in rs).items())),
            'climate_areas': {c: len({r['area'] for r in rs if r['climate'] == c})
                              for c in sorted({r['climate'] for r in rs})}}


def build(data, policy=None):
    policy = policy or SplitPolicy()
    check(set(ROLES) == set(PARTITIONS), 'Ruoli del manifest diversi dalle partizioni dello splitting.')
    rs, assign_sha, fit_sha, metadata_sha = rows(data, policy)
    parts = {k: [r for r in rs if r['part'] == k] for k in ROLES}
    d = {k: describe(v) for k, v in parts.items()}
    allowed = {a[:-4] for a in policy.train_areas}
    filtered = sum(r['area'] in allowed for r in rs)
    check(all(d[k]['n_windows'] for k in ('fit', 'selection', 'calibration')), 'Partizione vuota.')
    check(set(d['fit']['areas']) | set(d['selection']['areas']) | set(d['calibration']['areas']) <= allowed,
          'Finestre di aree non ammesse nel training.')
    val = parts['selection'] + parts['calibration']
    check(max(r['end'] for r in parts['fit']) < policy.train_cutoff_date <= policy.val_start_date
          <= min(r['start'] for r in val), 'Sovrapposizione temporale fra fit e validation.')
    return {
        'schema': 'greenearthnet.experiment_split.v2',
        'status': 'crop60_temporal_validation',
        'data_assignment_sha256': assign_sha,
        'scaler_fit_id_sha256': fit_sha,
        'metadata_sha256': metadata_sha,
        'split_policy': policy.to_dict(),
        # Quote rispetto alle finestre delle aree ammesse (le "finestre filtrate" della mail dei docenti).
        'fractions': {k: sum(r['area'] in allowed for r in parts[k]) / filtered for k in ROLES},
        'partitions': d,
        'notes': ['Aree come comunicato dai docenti (punto 1 dei chiarimenti); validation temporale di circa il 20%.',
                  'Fit prima del cutoff, validation dopo val_start: nessuna sovrapposizione temporale.',
                  'Selection/calibration: SHA-256 di (seed, area, indice); indipendente dal seed del modello.',
                  'IDs ordinati come root/nome_file:riga, delimitati da newline UTF-8.',
                  'Gli hash dei metadati non certificano il contenuto numerico degli array.']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True, type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--verify', type=Path)
    args = p.parse_args()
    if bool(args.out) == bool(args.verify):
        p.error('Indicare uno solo fra --out e --verify')
    m = build(args.data)
    if args.verify:
        check(json.loads(args.verify.read_text(encoding='utf-8')) == m, 'Manifest non riprodotto esattamente')
        print('OK: manifest identico; hash, aree e conteggi verificati')
    else:
        with args.out.open('x', encoding='utf-8', newline='\n') as f:
            json.dump(m, f, indent=2, sort_keys=True)
            f.write('\n')
    for role, r in m['partitions'].items():
        print(role, r['n_windows'], len(r['areas']), r['n_csv_groups'], r['ids_sha256'][:12], r['climate_windows'])


if __name__ == '__main__':
    main()
