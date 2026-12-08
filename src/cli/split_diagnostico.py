"""Riepilogo dello split interno: aree crop >= 60%, validation temporale (selection + calibration)."""

import hashlib
import json
from collections import Counter

from src.config import resolve_dataset_folder
from src.preprocessing.splitting import PARTITIONS, SplitPolicy


def main() -> None:
    root = resolve_dataset_folder("train")
    policy = SplitPolicy()
    counts, climates, areas = Counter(), {p: Counter() for p in PARTITIONS}, {p: set() for p in PARTITIONS}
    fp = hashlib.sha256()
    outside = 0
    files = sorted(root.glob("*.npz"))
    for path in files:
        records = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["metadata_records"]
        for i, r in enumerate(records):
            part = policy.classify(path.name, i, r["history_start"], r["future_end"])
            outside += path.name not in policy.train_areas
            counts[part] += 1
            climates[part][str(r["climate"])] += 1
            areas[part].add(path.name)
            fp.update(f"{path.name}:{i}:{part}\n".encode("utf-8"))
    filtered = sum(counts[p] for p in PARTITIONS) - outside
    missing = policy.train_areas - {p.name for p in files}
    if missing or not all(counts[p] for p in ("fit", "selection", "calibration")):
        raise ValueError(f"Split non valido; aree mancanti: {sorted(missing)}")
    print(f"File NPZ: {len(files)} | aree ammesse: {len(policy.train_areas)} | finestre filtrate: {filtered}")
    print(f"Taglio: fit fino al {policy.train_cutoff_date} (escluso), validation dal {policy.val_start_date}")
    for p in PARTITIONS:
        n = counts[p] - (outside if p == "excluded" else 0)
        print(f"{p:12} {n:8} ({n / filtered:.2%} delle filtrate) | aree: {len(areas[p])} | {dict(sorted(climates[p].items()))}")
    print(f"{'fuori elenco':12} {outside:8} (aree con meno del 60% di terreno coltivabile)")
    print(f"Impronta assegnazioni: {fp.hexdigest()}")


if __name__ == "__main__":
    main()
