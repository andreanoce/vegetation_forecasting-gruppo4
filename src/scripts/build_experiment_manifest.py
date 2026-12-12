"""Manifest congelato dello split interno, costruito solo dai metadati JSON del train ufficiale.

Aree crop >= 60% (configs/train_tiles_crop60.txt, elenco dei docenti) e validation interna
temporale (~20% delle finestre filtrate), divisa a meta' in selection e calibration (src.preprocessing.splitting).
Non apre array, target, ID/OOD o future_noise.

    python -m src.scripts.build_experiment_manifest --data DATA --out configs/split_manifest.json
    python -m src.scripts.build_experiment_manifest --data DATA --verify configs/split_manifest.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.protocol.manifest_builder import FOLDER, ROLES, build, check, describe, metadata, rows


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
