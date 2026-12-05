"""Riproduce lo split comune e, per confronto, lo split temporale di Gabriele."""

import hashlib
from collections import Counter

import numpy as np

from src.config import resolve_dataset_folder
from src.Prep.raw_data import RawArea, find_npz_files
from src.Prep.splitting import SplitPolicy


def main() -> None:
    root = resolve_dataset_folder("train")
    policy = SplitPolicy()
    parts = ("fit", "val_s", "val_t", "excluded")
    counts = Counter()
    climates = {p: Counter() for p in parts}
    areas = {p: set() for p in parts}
    fp = hashlib.sha256()
    keys = set()
    starts, origins, ends = [], [], []
    latest_fit, earliest_val = None, None
    beyond_target, beyond_cutoff = 0, 0
    files = find_npz_files(root, trusted_root=root)
    for path in files:
        area = RawArea(path, root)
        for i in range(len(area)):
            w = area.window(i)
            part = area.partition(i, policy)
            counts[part] += 1
            climates[part][w.climate] += 1
            areas[part].add(path.name)
            if w.semantic_key in keys:
                raise ValueError(f"Finestra semantica duplicata: {w.sample_id}")
            keys.add(w.semantic_key)
            starts.append(w.history_dates[0]); origins.append(w.future_dates[0]); ends.append(w.future_dates[-1])
            if part == "fit":
                end = w.future_dates[-1]
                latest_fit = end if latest_fit is None else max(latest_fit, end)
                beyond_target += int(end > w.target_dates[-1])
                beyond_cutoff += int(end >= np.datetime64(policy.train_cutoff_date))
            elif part == "val_t":
                start = w.history_dates[0]
                earliest_val = start if earliest_val is None else min(earliest_val, start)
            fp.update(f"{area.position_id(i)}:{part}\n".encode("utf-8"))
    total = sum(counts.values())
    if latest_fit is None or earliest_val is None or not counts["val_s"]:
        raise ValueError("Una partizione interna e' vuota.")
    gap = int((earliest_val - latest_fit) / np.timedelta64(1, "D"))
    overlap = areas["fit"] & areas["val_s"]
    missing = policy.spatial_val_areas - areas["val_s"]
    if gap <= 0 or overlap or missing or beyond_cutoff or beyond_target:
        raise ValueError("Violazione della separazione spazio-temporale.")
    print(f"File NPZ: {len(files)} | Train ufficiale: {total}")
    for p in parts:
        print(f"{p:12} {counts[p]:8} ({counts[p]/total:.2%}) | aree: {len(areas[p])}")
    print(f"Validation combinata: {counts['val_s'] + counts['val_t']}")
    print(f"Ultima covariata fit: {latest_fit} | Prima history val_t: {earliest_val} | gap: {gap} giorni")
    print(f"Sovrapposizioni fit/val_s: {len(overlap)} | Aree riservate mancanti: {len(missing)}")
    print(f"Future oltre target: {beyond_target} | Future oltre cutoff: {beyond_cutoff}")
    print(f"Chiavi semantiche uniche: {len(keys)} | SHA256 assegnazioni: {fp.hexdigest()}")
    print(f"{'Classe':12}" + "".join(f"{p:>12}" for p in parts))
    for c in sorted(set().union(*(v.keys() for v in climates.values()))):
        print(f"{c:12}" + "".join(f"{climates[p][c]:12}" for p in parts))
    # Alternativa storica: solo cronologia, senza holdout spaziale.
    s, o, e = map(np.array, (starts, origins, ends))
    order = np.argsort(o, kind="stable")
    cutoff = o[order[int(len(o)*0.8)]]
    val_start = cutoff + np.timedelta64(7, "D")
    fit, val = e < cutoff, s >= val_start
    print(f"Confronto Gabriele: cutoff={cutoff}, val_start={val_start}, "
          f"fit={fit.sum()}, val_t={val.sum()}, excluded={len(o)-fit.sum()-val.sum()}")


if __name__ == "__main__":
    main()
