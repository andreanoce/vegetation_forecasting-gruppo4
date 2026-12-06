"""Training e checkpoint comuni. Nessun uso degli split ufficiali per il fit."""
from __future__ import annotations

import hashlib
import importlib
import json
import math
from pathlib import Path
import subprocess
import platform
import time

import numpy as np
import torch

from src.config import FEATURE_NAMES, TARGET_NAMES, QUANTILES, PROJECT_ROOT
from src.Prep.scaler import ArcsinhScaler
from src.Prep.splitting import SplitPolicy
from src.Eval.contracts import (dataset_indices, dataset_provenance, model_inputs,
                                require_fit_loader, supervised_mask, validate_output)
from src.Eval.losses import MaskedPinballLoss

MODELS = {
    "cnn_grud": "Modelli.cnn_grud",
    "tft": "Modelli.tft",
    "gru_compact": "Modelli.gru_compact",
    "tsmixer": "Modelli.tsmixer",
    "tcn_delay": "Modelli.tcn_delay",
}
CHECKPOINT_SCHEMA = "greenearthnet.integration.v1"


def load_model_module(name):
    if name not in MODELS:
        raise ValueError(f"Modello non riconosciuto: {name}")
    return importlib.import_module(MODELS[name])


def code_identity():
    """Hash del codice effettivo, anche se il worktree non e' ancora committato."""
    h = hashlib.sha256()
    paths = sorted([*PROJECT_ROOT.glob("src/**/*.py"), *PROJECT_ROOT.glob("Modelli/**/*.py"),
                    PROJECT_ROOT / "scripts/orchestrator.py", PROJECT_ROOT / "scripts/build_experiment_manifest.py",
                    PROJECT_ROOT / "configs/split_manifest.json"])
    for path in paths:
        h.update(str(path.relative_to(PROJECT_ROOT)).encode() + b"\0")
        h.update(hashlib.sha256(path.read_bytes()).digest())
    def git(*args):
        try:
            return subprocess.check_output(["git", "-C", str(PROJECT_ROOT), *args], text=True,
                                           stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    status = git("status", "--porcelain")
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(status) if status is not None else None,
            "code_sha256": h.hexdigest()}


def observed_vi_mean(dataset):
    """Media empirica arcsinh sui soli indici storici realmente osservati nel fit selezionato."""
    dataset_provenance(dataset, fit=True)
    total, count = np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.int64)
    for i in range(len(dataset)):
        sample = dataset[i]
        x = sample["history_seq"][:, 18:21].astype(np.float64)
        observed = sample["history_observed_mask"][:, 18:21]
        total += np.where(observed, x, 0).sum(axis=0)
        count += observed.sum(axis=0)
    if (count == 0).any():
        raise ValueError("Nessuna osservazione storica valida per almeno un indice nel fit selezionato.")
    return torch.tensor(total / count, dtype=torch.float32)


def run_epoch(model, loader, device, optimizer=None):
    """Pinball normalizzata, accumulata per target valido; batch senza etichette esclusi."""
    training = optimizer is not None
    if training:
        require_fit_loader(loader)
    model.train(training)
    criterion = MaskedPinballLoss().to(device)
    total, count, skipped = 0., 0, 0
    steps = 0
    t0 = time.perf_counter()
    with torch.set_grad_enabled(training):
        for batch in loader:
            valid = supervised_mask(batch)
            n = int(valid.sum().item())
            if n == 0:
                skipped += 1
                continue
            if training:
                optimizer.zero_grad(set_to_none=True)
            pred = model(model_inputs(batch, device))
            validate_output(pred, valid.shape[0])
            loss = criterion(pred, batch["target_norm"].to(device), valid.to(device))
            if not torch.isfinite(loss):
                raise ValueError("Loss non finita.")
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                steps += 1
            total += float(loss.detach().item()) * n
            count += n
    if count == 0:
        raise ValueError("Epoca senza alcun target valido.")
    return {"loss": total / count, "n_valid": count, "skipped_batches": skipped,
            "optimizer_steps": steps, "seconds": time.perf_counter() - t0}


def save_checkpoint(path, model, name, hp, scaler, provenance, epoch, validation, *, debug):
    """Checkpoint d'inferenza, non resume del training. Solo tipi primitivi e tensori."""
    path = Path(path)
    payload = {"schema": CHECKPOINT_SCHEMA, "name": name,
               "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
               "args": {k: str(v) if isinstance(v, Path) else v for k, v in hp.items()},
               "epoch": int(epoch), "validation": validation,
               "feature_names": list(FEATURE_NAMES), "target_names": list(TARGET_NAMES),
               "quantiles": list(QUANTILES), "scaler": scaler.to_dict(),
               "split_policy": SplitPolicy().to_dict(), "provenance": provenance,
               "debug": bool(debug), "code": code_identity(), "torch_version": str(torch.__version__),
               "numpy_version": str(np.__version__), "python_version": platform.python_version(),
               "calibration": None}
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_checkpoint(path, device):
    """Non accetta checkpoint legacy privi di scaler e protocollo."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("Checkpoint legacy/non compatibile: manca il contratto di riproducibilita'.")
    for key, expected in (("feature_names", list(FEATURE_NAMES)), ("target_names", list(TARGET_NAMES)),
                          ("quantiles", list(QUANTILES)), ("split_policy", SplitPolicy().to_dict())):
        if ck.get(key) != expected:
            raise ValueError(f"Checkpoint incompatibile: {key}.")
    scaler = ArcsinhScaler.from_dict(ck["scaler"])
    scaler.validate_for_policy(SplitPolicy())
    if scaler.source != "fit_only":
        raise ValueError("Il checkpoint di integrazione deve usare lo scaler fit-only.")
    tr = ck["provenance"]["train"]
    if tr["split"] != "train" or tr["split_policy"] != ck["split_policy"] or tr["scaler_source"] != "fit_only":
        raise ValueError("Provenienza fit del checkpoint incoerente.")
    from Modelli.experiment_manifest import recipe_manifest, MANIFEST_SHA256, SUBSET_SEED
    manifest = recipe_manifest(ck["args"])
    recorded = ck["provenance"].get("experiment_manifest")
    if manifest is not None:
        if recorded != {"sha256": MANIFEST_SHA256, "subset_seed": SUBSET_SEED}:
            raise ValueError("Provenienza manifest del checkpoint incoerente.")
    elif recorded is not None:
        raise ValueError("Provenienza manifest senza ricetta.")
    module = load_model_module(ck["name"])
    model = module.build_model(list(FEATURE_NAMES), scaler, ck["args"])
    for key in ("f_mean", "f_std", "t_mean", "t_std"):
        if key in model.state_dict() and not torch.equal(model.state_dict()[key], ck["model"][key]):
            raise ValueError(f"Buffer {key} del checkpoint incoerente con lo scaler salvato.")
    model.load_state_dict(ck["model"], strict=True)
    if ck.get("calibration") is not None:
        from Modelli.calibration import wrap_checkpoint
        model = wrap_checkpoint(model, scaler, ck)
    return model.to(device).eval(), scaler, ck


def fit_model(module, args, train_loader, val_loaders, scaler, device, run_dir, *, calibration_reserved=None):
    """AdamW, scheduler e early stopping condivisi, usando esclusivamente validation interne."""
    provenance = {"train": require_fit_loader(train_loader), "validation": {}}
    if calibration_reserved is not None:
        from Modelli.advanced_protocol import INTERNAL
        from src.Eval.contracts import dataset_indices as _indices
        if set(calibration_reserved) != set(INTERNAL):
            raise ValueError("Provenienza calibration incompleta.")
        for split, info in calibration_reserved.items():
            root, ids = _indices(val_loaders[split].dataset)
            if (info["split"] != split or info["split_policy"] != provenance["train"]["split_policy"] or
                    info["scaler_source"] != "fit_only" or not info["n_windows"] or
                    any(root.partitions[i] != "selection" for i in ids)):
                raise ValueError("Reservation sovrapposta o incoerente con selection.")
        provenance["calibration_reserved"] = calibration_reserved
    from Modelli.advanced_protocol import INTERNAL
    if set(val_loaders) != set(INTERNAL):
        raise ValueError("Serve la validation interna del protocollo comune.")
    for split, loader in val_loaders.items():
        info = dataset_provenance(loader.dataset)
        if info["split"] != split or info["split_policy"] != provenance["train"]["split_policy"]:
            raise ValueError("Validation non conforme al protocollo.")
        provenance["validation"][split] = info
    for loader in (train_loader, *val_loaders.values()):
        root, _ = dataset_indices(loader.dataset)
        if root.scaler.to_dict() != scaler.to_dict():
            raise ValueError("Lo scaler del Dataset non coincide con quello del training.")
    if provenance["train"]["split_policy"] != SplitPolicy().to_dict():
        raise ValueError("Il fit non usa il protocollo comune.")
    from Modelli.experiment_manifest import check_training_roles
    manifest_info = check_training_roles(args, train_loader, val_loaders, calibration_reserved)
    if manifest_info is not None:
        provenance["experiment_manifest"] = manifest_info
    model = module.build_model(list(FEATURE_NAMES), scaler, vars(args)).to(device)
    if module.NAME == "cnn_grud":
        model.set_vi_mean(observed_vi_mean(train_loader.dataset).to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    fixed_budget = bool(getattr(args, "fixed_budget", False))
    scheduler = None if fixed_budget else torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=args.lr_factor, patience=args.lr_patience)
    n_params = sum(p.numel() for p in model.parameters())
    n_active = sum(p.numel() for p in model.parameters() if p.requires_grad)
    history, best, bad = [], math.inf, 0
    ckpt = Path(run_dir) / "best.pt"
    for ep in range(1, args.epochs + 1):
        lr_used = opt.param_groups[0]["lr"]
        tr = run_epoch(model, train_loader, device, opt)
        va = {split: run_epoch(model, loader, device) for split, loader in val_loaders.items()}
        if manifest_info is not None and (tr["skipped_batches"] or any(v["skipped_batches"] for v in va.values())):
            raise ValueError("Batch senza target nel protocollo fisso: budget non confrontabile.")
        if manifest_info is not None and (tr["optimizer_steps"] != len(train_loader) or any(v["optimizer_steps"] for v in va.values())):
            raise ValueError("Numero di optimizer step incompatibile con il budget fisso.")
        if args.val_reduction == "equal":
            score = sum(x["loss"] for x in va.values()) / len(va)
        else:
            score = sum(x["loss"] * x["n_valid"] for x in va.values()) / sum(x["n_valid"] for x in va.values())
        if scheduler is not None:
            scheduler.step(score)
        row = {"epoch": ep, "train": tr, "validation": va, "selection_loss": score,
               "selection_reduction": args.val_reduction, "lr": opt.param_groups[0]["lr"],
               "lr_used": lr_used, "fixed_budget": fixed_budget,
               "n_parameters": n_params, "n_trainable_parameters": n_active}
        history.append(row)
        print(json.dumps(row), flush=True)
        if score < best:
            best, bad = score, 0
            save_checkpoint(ckpt, model, module.NAME, vars(args), scaler, provenance, ep, row,
                            debug=args.limit > 0)
        else:
            bad += 1
            if not fixed_budget and bad >= args.patience:
                break
    (Path(run_dir) / "history.json").write_text(json.dumps(history, indent=2, allow_nan=False), encoding="utf-8")
    return load_checkpoint(ckpt, device)
