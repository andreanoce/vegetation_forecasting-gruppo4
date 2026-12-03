"""Specializzazione climatica CNN-GRU-D: adattamento di Modelli/finetune.py
(commit dbc403f6). Confronti a budget fisso; solo fit e selection interne.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import torch

from scripts.orchestrator import set_seed
from src.config import FEATURE_NAMES
from src.Eval.contracts import make_loader, dataset_provenance
from Modelli.training import (load_checkpoint, load_model_module, observed_vi_mean,
                              run_epoch, save_checkpoint, code_identity)
from Modelli.advanced_protocol import (reconstruct_fit, reconstruct_validation, eligible_climates,
    matched_training_sets, climate_subset, require_general_checkpoint, file_sha256)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--base-ckpt", type=Path, required=True)
    ap.add_argument("--climate", required=True, help="Classe Koppen; auto solo debug.")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--val-batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="Limite di finestre per variante; debug.")
    ap.add_argument("--freeze-encoder", action="store_true", help="Congela i pesi di CNN ed encoder nelle due varianti preaddestrate.")
    args = ap.parse_args()
    if (min(args.epochs, args.batch, args.val_batch) < 1 or args.limit < 0 or
            not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.wd) or args.wd < 0):
        ap.error("Epoche, batch e lr positivi; limit e wd non negativi.")
    return args


def freeze_encoder(model):
    for block in (model.cnn, model.encoder):
        block.requires_grad_(False)


def train_variant(model, name, train, selection, scaler, parent, parent_sha, args, device, out):
    """Riusa run_epoch, la loss, le protezioni e il salvataggio comuni.

    Niente scheduler/early stopping: budget fisso e LR costante in tutte le
    varianti. La validazione e' solo diagnostica, non seleziona il checkpoint.
    """
    set_seed(args.seed)
    loader = make_loader(train, args.batch, shuffle=True, seed=args.seed)
    parameters = [p for p in model.parameters() if p.requires_grad]
    if not parameters:
        raise ValueError("Nessun parametro allenabile.")
    opt = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.wd)
    history, steps = [], 0
    for ep in range(1, args.epochs+1):
        result = run_epoch(model, loader, device, opt)
        if result["skipped_batches"]:
            raise ValueError("Batch senza target: budget non confrontabile, rivedere il subset prima del confronto.")
        steps += len(loader)
        history.append(dict(epoch=ep, train=result, optimizer_steps=steps, lr=args.lr))
        print(name, json.dumps(history[-1], allow_nan=False), flush=True)
    val_losses = {split: run_epoch(model, make_loader(ds, args.val_batch), device)
                  for split, ds in selection.items()}
    provenance = {
        "train": dataset_provenance(train, fit=True),
        "validation": {split: dataset_provenance(ds) for split, ds in selection.items()},
        "finetuning": {
            "variant": name, "climate": args.climate, "parent_sha256": parent_sha,
            "parent_fit": parent["provenance"]["train"],
            "parent_selection": parent["provenance"]["validation"],
            "parent_recipe": {k: parent["args"][k] for k in ("seed", "limit", "calibration_fraction", "fixed_manifest", "manifest_sha256", "subset_seed") if k in parent["args"]},
            "parent_calibration_reserved": parent["provenance"].get("calibration_reserved"),
            "optimizer_steps": steps, "n_trainable_parameters": sum(p.numel() for p in parameters),
            "freeze_encoder_weights": bool(args.freeze_encoder and name != "from_scratch"),
            "schedule": "fixed_epochs_constant_lr", "seed": args.seed,
        },
    }
    if parent["provenance"].get("experiment_manifest") is not None:
        provenance["experiment_manifest"] = parent["provenance"]["experiment_manifest"]
    hp = dict(parent["args"], lr=args.lr, wd=args.wd, epochs=args.epochs, batch=args.batch,
              val_batch=args.val_batch, seed=args.seed, limit=args.limit, calibration_fraction=0.)
    checkpoint = out / f"{name}.pt"
    # Il flag debug eredita quello del pretraining, anche se limit=0 ora.
    save_checkpoint(checkpoint, model, "cnn_grud", hp, scaler, provenance, args.epochs,
                    {"selection_diagnostic": val_losses, "optimizer_steps": steps},
                    debug=bool(parent["debug"] or args.limit))
    (out / f"{name}_history.json").write_text(json.dumps(history, indent=2, allow_nan=False), encoding="utf-8")
    restored, _, ck = load_checkpoint(checkpoint, device)
    return restored, ck, checkpoint, steps


def main():
    from Modelli.main import select_device, safe_run_dir, checkpoint_info, evaluate_and_save
    from src.Eval import build_comparison_table
    args = parse_args()
    device = select_device(args.device)
    base, scaler, parent = load_checkpoint(args.base_ckpt, device)
    require_general_checkpoint(parent)
    if parent["name"] != "cnn_grud":
        raise ValueError("Il fine-tuning originale riguarda CNN-GRU-D.")
    if parent["code"]["code_sha256"] != code_identity()["code_sha256"]:
        raise ValueError("Codice cambiato dal fit generale: ricreare il checkpoint con A.5.1b.")
    train = reconstruct_fit(scaler, parent)
    selection, _ = reconstruct_validation(scaler, parent["args"], parent["provenance"]["validation"],
                                           parent["provenance"].get("calibration_reserved"))
    eligible = eligible_climates(train, selection)
    print("Classi ammissibili [fit, selection_s, selection_t]:", json.dumps(eligible), flush=True)
    if args.climate == "auto":
        if not (parent["debug"] or args.limit):
            raise ValueError("auto consentito soltanto per smoke test di debug.")
        if not eligible:
            raise ValueError("Nessuna classe comune alle tre partizioni selezionate: aumentare il subset di debug del fit generale.")
        args.climate = max(sorted(eligible), key=lambda c: (min(eligible[c]), eligible[c][0]))
    if args.climate not in eligible:
        raise ValueError("Classe senza finestre in fit o in almeno una selection interna.")
    specialized, general = matched_training_sets(train, args.climate, args.limit, args.seed)
    val_class = {split: climate_subset(ds, args.climate) for split, ds in selection.items()}
    out = safe_run_dir(args.run_dir, None)
    parent_sha = file_sha256(args.base_ckpt)
    models = {"general": (base, parent, args.base_ckpt)}
    updates = {}
    for name, ds in (("fine_tuned", specialized), ("general_matched", general), ("from_scratch", specialized)):
        set_seed(args.seed)  # prima della costruzione, non soltanto prima del loop
        if name == "from_scratch":
            module = load_model_module("cnn_grud")
            model = module.build_model(list(FEATURE_NAMES), scaler, parent["args"]).to(device)
            model.set_vi_mean(observed_vi_mean(ds).to(device))
        else:
            model = copy.deepcopy(base)
            if args.freeze_encoder:
                freeze_encoder(model)
        m, ck, path, steps = train_variant(model, name, ds, val_class, scaler, parent, parent_sha,
                                           args, device, out)
        models[name] = (m, ck, path)
        updates[name] = steps
    if len(set(updates.values())) != 1:
        raise RuntimeError("Budget di ottimizzazione non equivalente.")
    reports, empty = [], []
    for split, ds in selection.items():
        for role, same in (("class", True), ("other", False)):
            sub = climate_subset(ds, args.climate, same=same)
            label = f"{split}_{role}"
            if not len(sub):
                empty.append(label)
                continue
            loader = make_loader(sub, args.val_batch)
            for name, (m, ck, path) in models.items():
                reports.append(evaluate_and_save(m, loader, scaler, device, label, out,
                                                 name=name, checkpoint=checkpoint_info(path, ck)))
    build_comparison_table(reports, save_csv_path=out / "comparison.csv")
    build_comparison_table(reports, section="macro_overall", save_csv_path=out / "comparison_macro.csv")
    info = {"climate": args.climate, "eligible_counts": eligible, "n_windows_per_variant": len(specialized),
            "optimizer_steps": updates, "parent_sha256": parent_sha, "empty_groups": empty,
            "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "assessment_note": "Selection interna gia' usata per early stopping del modello generale; nessuna valutazione indipendente."}
    (out / "finetune.json").write_text(json.dumps(info, indent=2, allow_nan=False), encoding="utf-8")
    print("Fine-tuning:", json.dumps(info, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
