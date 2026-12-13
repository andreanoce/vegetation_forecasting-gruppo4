"""Costruisce il manifest dello split interno dai soli metadati del train."""

from __future__ import annotations
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path
from src.preprocessing.splitting import PARTITIONS, SplitPolicy

# Nome della cartella del train ufficiale e tupla ordinata dei quattro ruoli di partizione.
FOLDER = 'train_multi_output_clear_sky'
ROLES = ('fit', 'selection', 'calibration', 'excluded')


def check(ok, msg):
    # Helper di validazione locale.
    if not ok:
        raise ValueError(msg)


def metadata(data):
    # Restituisce in ordine deterministico le coppie (nome_area, dizionario_json) da uno zip o da una directory.
    if data.is_file():
        # Ramo archivio ZIP: legge i soli file JSON nella cartella del train che hanno un corrispondente NPZ.
        with zipfile.ZipFile(data) as z:
            prefix = f'PROJECT/DATA/{FOLDER}/'
            names = sorted(n for n in z.namelist()
                           if n.startswith(prefix) and n.endswith('.json') and n[:-5] + '.npz' in z.namelist())
            for name in names:
                yield Path(name).stem, json.loads(z.read(name))
    else:
        # Ramo directory su disco: accetta sia la cartella del train sia la cartella padre contenente FOLDER.
        root = data if data.name == FOLDER else data / FOLDER
        for path in sorted(root.glob('*.npz')):
            yield path.stem, json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))


def rows(data, policy):
    # Costruisce una riga canonica per ogni finestra nei metadati e aggiorna in streaming tre impronte SHA-256.
    result = []
    assignment, fit, meta_hash = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
    seen_areas = set()
    for area, meta in metadata(data):
        check(str(meta['area']) == area, f'Area errata: {area}')
        seen_areas.add(f'{area}.npz')
        for i, r in enumerate(meta['metadata_records']):
            # Estrae inizio history e fine future in formato ISO (YYYY-MM-DD) e ne verifica la cronologia.
            h, e = str(r['history_start'])[:10], str(r['future_end'])[:10]
            check(str(r['area']) == area and h < e, f'Metadati errati: {area}:{i}')
            pos = f'{area}.npz:{i}'
            # Classifica la finestra in fit, selection, calibration o excluded secondo la SplitPolicy.
            part = policy.classify(f'{area}.npz', i, h, e)
            row = {'part': part, 'area': area, 'climate': str(r['climate']), 'pos': pos, 'csv': str(r['csv']),
                   'start': h, 'origin': str(r['history_end'])[:10],
                   'first_target': str(r['future_start'])[:10], 'end': e}
            # Aggiorna gli hash dell'assegnazione globale, del solo fit (per lo scaler fit-only) e dello snapshot JSON.
            assignment.update(f'{pos}:{part}\n'.encode())
            if part == 'fit':
                fit.update(f'{pos}:fit\n'.encode())
            meta_hash.update((json.dumps(row, sort_keys=True, separators=(',', ':')) + '\n').encode())
            result.append(row)
    # Verifica che tutte le aree richieste dalla policy siano presenti e che non esistano ID posizionali duplicati.
    check(policy.train_areas <= seen_areas,
          f'Aree di training mancanti: {sorted(policy.train_areas - seen_areas)}')
    check(len({r['pos'] for r in result}) == len(result), 'ID duplicati')
    return result, assignment.hexdigest(), fit.hexdigest(), meta_hash.hexdigest()


def describe(rs):
    # Aggrega aree distinte, numero finestre, gruppi (area, CSV), SHA-256 degli ID ordinati e distribuzioni climatiche.
    ids = [f'{FOLDER}/{r["pos"]}' for r in rs]
    return {'areas': sorted({r['area'] for r in rs}), 'n_windows': len(rs),
            'n_csv_groups': len({(r['area'], r['csv']) for r in rs}),
            'ids_sha256': hashlib.sha256(''.join(i + '\n' for i in ids).encode()).hexdigest(),
            'climate_windows': dict(sorted(Counter(r['climate'] for r in rs).items())),
            'climate_areas': {c: len({r['area'] for r in rs if r['climate'] == c})
                              for c in sorted({r['climate'] for r in rs})}}


def build(data, policy=None):
    # Genera e valida il dizionario completo del manifest congelato dello split interno.
    policy = policy or SplitPolicy()
    check(set(ROLES) == set(PARTITIONS), 'Ruoli del manifest diversi dalle partizioni dello splitting.')
    # Raccoglie tutte le righe classificate e calcola le statistiche descrittive per ciascun ruolo.
    rs, assign_sha, fit_sha, metadata_sha = rows(data, policy)
    parts = {k: [r for r in rs if r['part'] == k] for k in ROLES}
    d = {k: describe(v) for k, v in parts.items()}
    # Ricava i codici area ammessi (senza suffisso '.npz') e conta le finestre appartenenti alle aree crop >= 60%.
    allowed = {a[:-4] for a in policy.train_areas}
    filtered = sum(r['area'] in allowed for r in rs)
    # Verifica non-vuotezza delle tre partizioni attive, appartenenza alle sole aree ammesse e separazione temporale netta.
    check(all(d[k]['n_windows'] for k in ('fit', 'selection', 'calibration')), 'Partizione vuota.')
    check(set(d['fit']['areas']) | set(d['selection']['areas']) | set(d['calibration']['areas']) <= allowed,
          'Finestre di aree non ammesse nel training.')
    val = parts['selection'] + parts['calibration']
    check(max(r['end'] for r in parts['fit']) < policy.train_cutoff_date <= policy.val_start_date
          <= min(r['start'] for r in val), 'Sovrapposizione temporale fra fit e validation.')
    # Assembla il manifest finale v2 con hash, policy, frazioni relative alle aree filtrate, partizioni e note metodologiche.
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