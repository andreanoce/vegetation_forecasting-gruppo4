import argparse
from collections import Counter
from datetime import date

import numpy as np

from src.config import resolve_dataset_folder
from src.preprocessing.preprocessing import preprocess_window
from src.preprocessing.raw_data import RawArea, find_npz_files, read_area_metadata
from src.preprocessing.scaler import ArcsinhScaler
from src.preprocessing.splitting import SplitPolicy, _to_iso_date


SPLITS = ("train", "val_id", "ood_s", "ood_t")


def metadata_counts(files):
    """Conta le finestre per split leggendo i metadati."""
    counts = Counter()
    for path in files:
        for record in read_area_metadata(path):
            dates = tuple(date.fromisoformat(_to_iso_date(record[key])) for key in
                          ("history_start", "history_end", "future_start", "future_end"))
            if (str(record.get("area")) != path.stem or not record.get("csv")
                    or not dates[0] <= dates[1] < dates[2] <= dates[3]):
                raise ValueError(f"{path.with_suffix('.json')}: record di finestra incoerente.")
            counts["windows"] += 1
    return counts


def fit_counts(files, root, scaler):
    """Conta le finestre della partizione di fit."""
    counts = Counter()
    seen = set()
    policy = SplitPolicy()
    if policy.train_areas - {p.name for p in files}:
        raise ValueError("Mancano aree crop60 nel train.")
    for path in files:
        if path.name not in policy.train_areas:
            continue
        area = RawArea(path, root, strict=True, trusted_pickle=True)
        for i in range(len(area)):
            if area.partition(i, policy) != "fit":
                continue
            w = area.window(i)
            if w.semantic_key in seen:
                raise ValueError(f"Chiave semantica ripetuta nel fit: {w.sample_id}")
            seen.add(w.semantic_key)
            out = preprocess_window(w.history, w.future, w.target, w.positions, w.climate,
                                    scaler, w.target_mask,
                                    history_mask=w.history_mask, future_mask=w.future_mask)
            for key, value in out.items():
                if isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.floating):
                    ok = ~np.isinf(value) if key == "last_clear_target_raw" else np.isfinite(value)
                    if not ok.all():
                        raise ValueError(f"Output non finito: {w.sample_id} {key}")
            counts["windows"] += 1
            counts["valid_targets"] += int(out["target_valid"].sum())
    return counts


def main() -> None:
    """Stampa il riepilogo diagnostico del dataset."""
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--split", choices=(*SPLITS, "all"), default="all")
    ap.add_argument("--transform", action="store_true", help="Controllo numerico del fit, solo con --split train.")
    ap.add_argument("--scaler-path", help="Scaler fit-only salvato, richiesto con --transform.")
    args = ap.parse_args()
    if args.transform and (args.split != "train" or not args.scaler_path):
        ap.error("--transform è ammesso solo con --split train e --scaler-path.")
    if args.scaler_path and not args.transform:
        ap.error("--scaler-path richiede --transform.")
    scaler = None
    if args.transform:
        from src.protocol.experiment_manifest import load_manifest
        scaler = ArcsinhScaler.from_json(args.scaler_path)
        manifest = load_manifest()
        scaler.validate_for_policy(SplitPolicy())
        if (scaler.source != "fit_only"
                or scaler.provenance["fit_windows"] != manifest["partitions"]["fit"]["n_windows"]
                or scaler.provenance["fit_id_sha256"] != manifest["scaler_fit_id_sha256"]):
            ap.error("Serve lo scaler fit-only del manifest canonico.")
    for split in SPLITS if args.split == "all" else (args.split,):
        root = resolve_dataset_folder(split)
        files = find_npz_files(root, trusted_root=root)
        counts = metadata_counts(files)
        print(f"{split}: {len(files)} NPZ censiti, {counts['windows']} record JSON", flush=True)
        if scaler is not None:
            result = fit_counts(files, root, scaler)
            print(f"Solo fit: {result['windows']} finestre, {result['valid_targets']} target validi", flush=True)


if __name__ == "__main__":
    main()
