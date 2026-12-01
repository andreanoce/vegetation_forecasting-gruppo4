"""Controlla tutte le finestre grezze; non stima parametri sugli split di valutazione."""

import argparse
from collections import Counter

from src.config import resolve_dataset_folder
from src.Prep.raw_data import RawArea, find_npz_files
from src.Prep.preprocessing import preprocess_window
from src.Prep.scaler import ArcsinhScaler
import numpy as np


SPLITS = ("train", "val_id", "ood_s", "ood_t")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=(*SPLITS, "all"), default="all")
    ap.add_argument("--transform", action="store_true", help="Verifica anche ogni finestra trasformata")
    ap.add_argument("--scaler-path", default=None, help="Scaler gia' stimato, da usare con --transform")
    args = ap.parse_args()
    if args.scaler_path and not args.transform:
        ap.error("--scaler-path richiede --transform.")
    scaler = (ArcsinhScaler.from_json(args.scaler_path) if args.scaler_path else ArcsinhScaler()) if args.transform else None
    for split in SPLITS if args.split == "all" else (args.split,):
        root = resolve_dataset_folder(split)
        files = find_npz_files(root, trusted_root=root)
        counts = Counter()
        seen = set()
        for p in files:
            a = RawArea(p, root, strict=True)
            # Le chiavi contengono l'area: le collisioni sono verificate per file.
            first = {}
            for i in range(len(a)):
                w = a.window(i)
                if w.semantic_key in seen:
                    if split == "train":
                        raise ValueError(f"Chiave semantica ripetuta nel train: {w.sample_id}")
                    counts["repeated_semantic_key_rows"] += 1
                    old = first.get(w.semantic_key)
                    if old is not None:
                        equal = {k: np.array_equal(getattr(old, k), getattr(w, k), equal_nan=True)
                                 for k in ("history", "future", "target", "history_mask", "future_mask", "target_mask", "positions")}
                        counts["all_arrays_same_as_first"] += int(all(equal.values()))
                        for k in ("history", "future", "target"):
                            counts[f"same_{k}_as_first"] += int(equal[k])
                else:
                    first[w.semantic_key] = w
                seen.add(w.semantic_key)
                counts["windows"] += 1
                counts["history_days"] += len(w.history)
                counts["future_days"] += len(w.future)
                counts["valid_targets"] += int((~w.target_mask).sum())
                if scaler is not None:
                    out = preprocess_window(w.history, w.future, w.target, w.positions, w.climate,
                                            scaler, w.target_mask, history_mask=w.history_mask,
                                            future_mask=w.future_mask)
                    for k, v in out.items():
                        if isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.floating):
                            ok = ~np.isinf(v) if k == "last_clear_target_raw" else np.isfinite(v)
                            if not ok.all():
                                raise ValueError(f"Output non finito: {w.sample_id} {k}")
        for key in ("repeated_semantic_key_rows", "all_arrays_same_as_first"):
            counts.setdefault(key, 0)
        print(f"{split:8} | file={len(files):3} | {dict(counts)} | unique_semantic_keys={len(seen)} | schema OK", flush=True)
    print("Controlli strutturali completati. Nessun fit su split di valutazione.")


if __name__ == "__main__":
    main()
