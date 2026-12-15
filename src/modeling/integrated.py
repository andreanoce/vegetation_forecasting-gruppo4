from __future__ import annotations

import json

import numpy as np
from torch.utils.data import Subset

from src.protocol.advanced_protocol import (
    provenance_with_areas, reconstruct_validation, reserve_calibration, sample_subset,
)
from src.protocol.experiment_manifest import (
    MANIFEST_PATH, MANIFEST_SHA256, SUBSET_SEED, check_partition, guard_stage,
    load_manifest, split_fixed_validation, verify_metadata_snapshot,
)
from src.modeling.training import fit_model, load_checkpoint
from src.evaluation.baselines import DeterministicPersistenceBaseline, ProbabilisticPersistenceBaseline
from src.evaluation.evaluator import build_comparison_table
from src.preprocessing.contracts import make_loader
from src.preprocessing.dataset import GreenEarthNetDataset
from src.preprocessing.scaler import ArcsinhScaler
from src.config import DATA_DIR
from src.core.paths import create_run_dir
from src.core.runtime import select_device, set_seed
from src.evaluation.service import evaluate_and_save
from src.modeling.checkpoints import checkpoint_info
from src.modeling.registry import load_model_module
from src.protocol.inputs import INTERNAL


def selected_dataset(split, scaler, limit, seed, data_dir=None, *, trusted_npz=False):
    """Crea il dataset di uno split, eventualmente sottocampionato."""
    ds = GreenEarthNetDataset(split=split, data_dir=data_dir, scaler=scaler,
                              climate_dropout_prob=0, weather_dropout_prob=0,
                              trusted_custom_npz=trusted_npz)
    if limit and limit < len(ds):
        ids = np.random.default_rng(seed).choice(len(ds), limit, replace=False)
        ds = Subset(ds, sorted(ids.tolist()))
    return ds


def safe_run_dir(path, data_dir):
    """Crea la cartella del run fuori dalla cartella dei dati."""
    return create_run_dir(path, DATA_DIR, data_dir)


def execute(args):
    """Esegue training e/o valutazione secondo la modalita' scelta."""
    guard_stage(args)
    set_seed(args.seed)
    device = select_device(args.device)
    print(f"P.5.1 | {args.mode} | {args.run_scope} | {device}", flush=True)
    if args.mode == "train":
        manifest = load_manifest() if args.fixed_manifest else None
        if manifest is not None:
            verify_metadata_snapshot(manifest)
            args.manifest_sha256 = MANIFEST_SHA256
            args.subset_seed = SUBSET_SEED
        run_dir = safe_run_dir(args.run_dir, None)
        scaler = ArcsinhScaler.from_json(args.scaler_path) if args.scaler_path else ArcsinhScaler.fit_on_train()
        if scaler.source != "fit_only":
            raise ValueError("Serve lo scaler fit-only.")
        scaler.to_json(run_dir / "scaler.json")
        if manifest is not None:
            full_train = selected_dataset("train", scaler, 0, SUBSET_SEED)
            check_partition(full_train, manifest, "fit")
            train = sample_subset(full_train, args.limit, SUBSET_SEED)
            del full_train
        else:
            train = selected_dataset("train", scaler, args.limit, args.seed)
        val_limit = max(1, args.limit // 4) if args.limit else 0
        vals, reserved = {}, {}
        validation_seed = SUBSET_SEED if manifest is not None else args.seed
        for split in INTERNAL:
            full = selected_dataset(split, scaler, 0, validation_seed)
            if manifest is not None:
                selection, calibration = split_fixed_validation(full, manifest)
                selection = sample_subset(selection, val_limit, validation_seed)
                calibration = sample_subset(calibration, val_limit, validation_seed)
            else:
                selection, calibration = reserve_calibration(full, args.calibration_fraction, validation_seed, val_limit)
            vals[split] = selection
            reserved[split] = provenance_with_areas(calibration)
        (run_dir / "calibration_reserved.json").write_text(
            json.dumps(reserved, indent=2, allow_nan=False), encoding="utf-8")
        if manifest is not None:
            (run_dir / "split_manifest.json").write_bytes(MANIFEST_PATH.read_bytes())
        tr = make_loader(train, args.batch, shuffle=True, seed=args.seed, num_workers=args.num_workers)
        va = {s: make_loader(ds, args.val_batch, seed=args.seed, num_workers=args.num_workers) for s, ds in vals.items()}
        model, scaler, ck = fit_model(load_model_module(args.model), args, tr, va, scaler, device, run_dir,
                                      calibration_reserved=reserved)
        ck_info = checkpoint_info(run_dir / "best.pt", ck)
        models = {args.model: model}
        if args.baselines:
            fb = scaler.target_mean.tolist()
            models["persistence"] = DeterministicPersistenceBaseline(fallback_values=fb)
            models["persistence_prob"] = ProbabilisticPersistenceBaseline(fallback_values=fb).fit(
                make_loader(train, args.val_batch, seed=args.seed))
            models["persistence_prob"].save(run_dir / "persistence_prob.json")
        reports = [evaluate_and_save(m, loader, scaler, device, s, run_dir, name=n,
                                     plots=args.plots, checkpoint=ck_info if n == args.model else None)
                   for s, loader in va.items() for n, m in models.items()]
        build_comparison_table(reports, save_csv_path=run_dir / "comparison.csv")
        build_comparison_table(reports, section="macro_overall", save_csv_path=run_dir / "comparison_macro.csv")
        return
    model, scaler, ck = load_checkpoint(args.ckpt, device)
    guard_stage(args, ck)
    run_dir = safe_run_dir(args.run_dir, args.data_dir)
    ft = ck["provenance"].get("finetuning")
    reserved = ck["provenance"].get("calibration_reserved")
    if args.split in INTERNAL:
        if ft is None:
            selection, _ = reconstruct_validation(scaler, ck["args"], ck["provenance"]["validation"], reserved)
        else:
            selection, _ = reconstruct_validation(scaler, ft["parent_recipe"], ft["parent_selection"],
                                                   ft["parent_calibration_reserved"])
        ds = sample_subset(selection[args.split], args.limit, args.seed)
    else:
        ds = selected_dataset(args.split, scaler, args.limit, args.seed, args.data_dir,
                              trusted_npz=args.trusted_npz)
    loader = make_loader(ds, args.val_batch, seed=args.seed, num_workers=args.num_workers)
    name = ck["name"]
    if ck.get("calibration") is not None:
        name += "_calibrated"
    if ft is not None:
        name += "_" + ft["variant"]
    evaluate_and_save(model, loader, scaler, device, args.split, run_dir, name=name,
                      plots=args.plots, inference_only=args.mode == "predict",
                      checkpoint=checkpoint_info(args.ckpt, ck))
