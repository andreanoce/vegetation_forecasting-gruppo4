"""Entry point provvisorio A.5.1a; il preprocessing resta in src/Prep.

Training e debug solo sulle partizioni interne. Estensioni A.5.1b: reservation
per calibration empirica e fine-tuning climatico a budget fisso.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset

from scripts.orchestrator import get_device, set_seed
from src.config import DATA_DIR
from src.Prep.dataset import GreenEarthNetDataset
from src.Prep.scaler import ArcsinhScaler
from src.Eval import (DeterministicPersistenceBaseline, ProbabilisticPersistenceBaseline,
                      evaluate_model, save_evaluation_results, build_comparison_table,
                      generate_all_report_plots)
from src.Eval.contracts import make_loader, dataset_provenance
from Modelli.training import MODELS, load_model_module, fit_model, load_checkpoint, code_identity
from Modelli.advanced_protocol import (reserve_calibration, provenance_with_areas,
                                       reconstruct_validation, sample_subset)

from Modelli.experiment_manifest import (MANIFEST_PATH, MANIFEST_SHA256, SUBSET_SEED, load_manifest,
    verify_metadata_snapshot, check_partition, split_fixed_validation, guard_stage)

INTERNAL = ("train_val_s", "train_val_t")
OFFICIAL = ("val_id", "ood_s", "ood_t")


def parse_args():
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre.add_argument("--model", choices=tuple(MODELS), default="cnn_grud")
    module = load_model_module(pre.parse_known_args()[0].model)
    ap = argparse.ArgumentParser(description=__doc__, parents=[pre], allow_abbrev=False)
    module.build_parser(ap)
    ap.set_defaults(ckpt=None)
    from Modelli.ablations import ABLATIONS, validate_ablation
    ap.add_argument("--ablation", choices=ABLATIONS, default="none")
    ap.add_argument("--fixed-budget", action="store_true", help="LR costante, tutte le epoche, best checkpoint conservato.")
    ap.add_argument("--mode", choices=("train", "eval", "predict"), required=True)
    ap.add_argument("--split", choices=(*INTERNAL, "train_val", *OFFICIAL, "custom"))
    ap.add_argument("--data-dir", type=Path, help="Solo per predict/eval custom.")
    ap.add_argument("--run-dir", type=Path, required=True, help="Nuova directory risultati (fuori da DATA).")
    ap.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    ap.add_argument("--val-batch", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--scaler-path", type=Path, help="Scaler fit-only gia' verificato; solo training.")
    ap.add_argument("--val-reduction", choices=("pooled", "equal"), default="equal",
                    help="Provvisorio: pinball normalizzata pooled o media equa delle due validation.")
    ap.add_argument("--fixed-manifest", action="store_true", help="Protocollo A.5.2.8, obbligatorio per training completo.")
    ap.add_argument("--calibration-fraction", type=float, default=0.,
                    help="Riserva intere aree da entrambe le validation; 0 disabilita.")
    ap.add_argument("--baselines", action="store_true", help="Stima baseline solo sul fit durante training.")
    ap.add_argument("--plots", action="store_true")
    ap.add_argument("--official-final", action="store_true", help="Evaluation ufficiale esplicita, solo dopo freeze.")
    args = ap.parse_args()
    try:
        validate_ablation(args.model, args.ablation)
    except ValueError as exc:
        ap.error(str(exc))
    if args.mode != "train" and (args.ablation != "none" or args.fixed_budget):
        ap.error("Ablation e fixed-budget solo in train; eval/predict usano la ricetta del checkpoint.")
    if not np.isfinite(args.calibration_fraction) or not 0 <= args.calibration_fraction <= .5:
        ap.error("calibration-fraction deve essere in [0, 0.5].")
    if args.fixed_manifest and (args.mode != "train" or args.calibration_fraction or args.val_reduction != "equal"):
        ap.error("fixed-manifest solo in train, senza calibration-fraction e con val-reduction equal.")
    if args.calibration_fraction and args.mode != "train":
        ap.error("Reservation di calibration solo in modalita' train.")
    if min(args.batch, args.val_batch, args.epochs, args.patience) <= 0 or args.limit < 0 or args.num_workers < 0:
        ap.error("Batch, epochs, patience positivi; limit e workers non negativi.")
    if args.mode == "train":
        if args.split or args.data_dir or args.ckpt or args.official_final:
            ap.error("Training esclusivamente sul fit/validation comune; non specificare split, data-dir, ckpt o official-final.")
    else:
        if args.ckpt is None or args.split is None or args.scaler_path or args.baselines:
            ap.error("Eval/predict richiedono ckpt e split; scaler dal checkpoint; niente fit/baselines.")
        if (args.split == "custom") != (args.data_dir is not None):
            ap.error("--data-dir richiesto solo per split custom.")
        if args.split in OFFICIAL and (args.mode != "eval" or not args.official_final or args.limit):
            ap.error("Gli split ufficiali richiedono --mode eval --official-final dopo il freeze.")
        if args.official_final and args.split not in OFFICIAL:
            ap.error("--official-final solo per gli split ufficiali.")
        if args.mode == "predict" and args.plots:
            ap.error("Predict senza metriche supervisionate; esporta le predizioni.")
    return args


def select_device(value):
    device = get_device() if value == "auto" else torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA non disponibile.")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS non disponibile.")
    return device


def selected_dataset(split, scaler, limit, seed, data_dir=None):
    ds = GreenEarthNetDataset(split=split, data_dir=data_dir, scaler=scaler,
                              climate_dropout_prob=0, weather_dropout_prob=0)
    if limit and limit < len(ds):
        ids = np.random.default_rng(seed).choice(len(ds), limit, replace=False)
        ds = Subset(ds, sorted(ids.tolist()))
    return ds


def safe_run_dir(path, data_dir):
    p = Path(path).expanduser().resolve()
    for source in (DATA_DIR, data_dir):
        if source is not None:
            root = Path(source).expanduser().resolve()
            if root.is_file():
                root = root.parent
            if p == root or p.is_relative_to(root):
                raise ValueError("Output vietato dentro la directory dei dati.")
    p.mkdir(parents=True, exist_ok=False)
    return p


def evaluate_and_save(model, loader, scaler, device, split, run_dir, *, name=None, plots=False,
                      inference_only=False, checkpoint=None):
    report = evaluate_model(model, loader, scaler=scaler, device=device, model_name=name,
                            split_name=split, return_predictions=True, inference_only=inference_only)
    report["metadata"].update(run_id=run_dir.name, code=code_identity(), scaler=scaler.to_dict(),
                              data=dataset_provenance(loader.dataset), checkpoint=checkpoint)
    if getattr(model, "fit_provenance", None) is not None:
        report["metadata"].update(baseline_fit=model.fit_provenance,
                                  residual_counts=model.residual_counts)
    save_evaluation_results(report, run_dir, save_predictions=True)
    if plots:
        generate_all_report_plots(report, run_dir / "plots")
    report.pop("predictions", None)
    if not inference_only:
        print(name or getattr(model, "name", type(model).__name__), split, report["overall"], flush=True)
    else:
        print("Predict:", report["prediction_diagnostics"], flush=True)
    return report


def checkpoint_info(path, ck):
    return {"path": str(Path(path).resolve()), "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            "epoch": ck["epoch"], "debug": ck["debug"], "code": ck["code"],
            "calibration": ck.get("calibration"), "finetuning": ck["provenance"].get("finetuning"),
            "experiment_manifest": ck["provenance"].get("experiment_manifest")}


def main():
    args = parse_args()
    guard_stage(args)
    set_seed(args.seed)
    device = select_device(args.device)
    print(f"P.5.1 | {args.mode} | {device}", flush=True)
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
        reserved = None
        if manifest is not None:
            vals, reserved = {}, {}
            for s in INTERNAL:
                full = selected_dataset(s, scaler, 0, SUBSET_SEED)
                sel, cal = split_fixed_validation(full, manifest)
                vals[s] = sample_subset(sel, val_limit, SUBSET_SEED)
                reserved[s] = provenance_with_areas(sample_subset(cal, val_limit, SUBSET_SEED))
            (run_dir / "calibration_reserved.json").write_text(json.dumps(reserved, indent=2, allow_nan=False), encoding="utf-8")
            (run_dir / "split_manifest.json").write_bytes(MANIFEST_PATH.read_bytes())
        elif args.calibration_fraction:
            vals, reserved = {}, {}
            for s in INTERNAL:
                full = selected_dataset(s, scaler, 0, args.seed)
                vals[s], cal = reserve_calibration(full, args.calibration_fraction, args.seed, val_limit)
                reserved[s] = provenance_with_areas(cal)
            (run_dir / "calibration_reserved.json").write_text(json.dumps(reserved, indent=2, allow_nan=False), encoding="utf-8")
        else:
            vals = {s: selected_dataset(s, scaler, val_limit, args.seed) for s in INTERNAL}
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
    if args.split in (*INTERNAL, "train_val") and (reserved is not None or ft is not None):
        if args.split == "train_val":
            raise ValueError("Checkpoint con reservation o fine-tuning: indicare train_val_s o train_val_t separatamente.")
        if ft is None:
            selection, _ = reconstruct_validation(scaler, ck["args"], ck["provenance"]["validation"], reserved)
        else:
            selection, _ = reconstruct_validation(scaler, ft["parent_recipe"], ft["parent_selection"],
                                                   ft["parent_calibration_reserved"])
        ds = sample_subset(selection[args.split], args.limit, args.seed)
    else:
        ds = selected_dataset(args.split, scaler, args.limit, args.seed, args.data_dir)
    loader = make_loader(ds, args.val_batch, seed=args.seed, num_workers=args.num_workers)
    name = ck["name"]
    if ck.get("calibration") is not None:
        name += "_calibrated"
    if ft is not None:
        name += "_" + ft["variant"]
    evaluate_and_save(model, loader, scaler, device, args.split, run_dir, name=name,
                      plots=args.plots, inference_only=args.mode == "predict",
                      checkpoint=checkpoint_info(args.ckpt, ck))


if __name__ == "__main__":
    main()
