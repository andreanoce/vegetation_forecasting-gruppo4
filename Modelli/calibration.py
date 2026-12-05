"""Calibrazione empirica di riferimento, NON il modulo originale di Gabriele.

Fattori per indice in scala raw. Nessuna garanzia conformale. La stima usa
esclusivamente le aree interne riservate prima della selezione del checkpoint.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.config import TARGET_NAMES, QUANTILES
from src.Eval.contracts import make_loader, validate_output
from Modelli.advanced_protocol import reconstruct_validation, require_general_checkpoint, file_sha256

SCHEME = "empirical_raw_interval_scale_v1"
NOMINAL = .8


def fit_interval_scale(predictions):
    """Statistica d'ordine ceil(0.8*n) dei moltiplicatori minimi di copertura.

    Richiede intervalli strettamente positivi sui target validi; nessun fallback
    silenzioso per un indice assente. Le finestre sono dipendenti: coverage empirica.
    """
    p = np.asarray(predictions["y_pred"], dtype=np.float64)
    y = np.asarray(predictions["y_true"], dtype=np.float64)
    mask = np.asarray(predictions["target_valid"])
    if y.ndim != 3 or y.shape[1:] != (3, 3) or p.shape != (*y.shape, 3) or mask.shape != y.shape:
        raise ValueError("Shape delle predizioni/etichette di calibration non valida.")
    if not np.isin(mask, [0, 1]).all() or not np.isfinite(y[mask.astype(bool)]).all():
        raise ValueError("Maschera o target validi non finiti.")
    if not np.isfinite(p).all() or (np.diff(p, axis=-1) < 0).any():
        raise ValueError("Predizioni non finite o crossing.")
    factors, counts = [], []
    for j in range(len(TARGET_NAMES)):
        valid = mask[..., j].astype(bool)
        lo, med, hi = (p[..., j, q][valid] for q in range(3))
        obs = y[..., j][valid]
        if not len(obs) or np.any(med <= lo) or np.any(hi <= med):
            raise ValueError(f"{TARGET_NAMES[j]}: target assenti o semilarghezze nulle.")
        score = np.maximum(0., np.maximum((med-obs)/(med-lo), (obs-med)/(hi-med)))
        n = len(score)
        rank = (4*n + 4) // 5  # ceil(0.8*n) senza arrotondamento floating point
        k = float(np.partition(score, rank-1)[rank-1])
        if not math.isfinite(k) or k > np.finfo(np.float32).max:
            raise ValueError("Fattore di calibration non rappresentabile.")
        # Arrotondamento verso l'alto per evitare di ridurre il quantile empirico.
        k32 = np.float32(k)
        if float(k32) < k:
            k32 = np.nextafter(k32, np.float32(np.inf))
        factors.append(float(k32)); counts.append(int(n))
    return factors, counts


def scale_intervals(pred, factors):
    """Mantiene bitwise la mediana raw; k=1 e' identita' anche in floating point."""
    validate_output(pred, pred.shape[0])
    k = torch.as_tensor(factors, dtype=pred.dtype, device=pred.device)
    if k.shape != (3,) or not torch.isfinite(k).all() or (k < 0).any():
        raise ValueError("Tre fattori finiti e non negativi richiesti.")
    lo, med, hi = pred.unbind(-1)
    low = torch.where(k == 1, lo, med - k * (med-lo))
    high = torch.where(k == 1, hi, med + k * (hi-med))
    out = torch.stack((low, med, high), dim=-1)
    validate_output(out, pred.shape[0])
    return out


class CalibratedModel(nn.Module):
    output_is_normalized = False

    def __init__(self, model, scaler, factors):
        super().__init__()
        self.model = model
        self.scaler = scaler
        k = torch.as_tensor(factors, dtype=torch.float32)
        if k.shape != (3,) or not torch.isfinite(k).all() or (k < 0).any():
            raise ValueError("Fattori di calibration non validi.")
        self.register_buffer("factors", k)
        self.name = f"{getattr(model, 'name', 'model')}_calibrated"

    def forward(self, batch):
        pred = self.model(batch)
        if self.model.output_is_normalized:
            pred = self.scaler.inverse_transform_target(pred, target_axis=-2)
        return scale_intervals(pred, self.factors)


def wrap_checkpoint(model, scaler, ck):
    record = ck.get("calibration")
    if record is None:
        return model
    if (record.get("scheme") != SCHEME or record.get("scale") != "raw" or
            record.get("nominal") != NOMINAL or record.get("target_names") != list(TARGET_NAMES) or
            record.get("quantiles") != list(QUANTILES)):
        raise ValueError("Schema di calibration del checkpoint incompatibile.")
    if (not ck["provenance"].get("calibration_reserved") or
            record.get("fit") != ck["provenance"]["calibration_reserved"]):
        raise ValueError("Provenienza della calibration incompatibile.")
    counts = record.get("n_valid", [])
    if len(counts) != 3 or any(type(n) is not int or n <= 0 for n in counts):
        raise ValueError("Conteggi di calibration non validi.")
    return CalibratedModel(model, scaler, record["factors"])


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--base-ckpt", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()
    if args.batch < 1:
        ap.error("Batch positivo richiesto.")
    return args


def main():
    from Modelli.main import select_device, safe_run_dir, evaluate_and_save, checkpoint_info
    from Modelli.training import load_checkpoint, code_identity
    from src.Eval import evaluate_model, build_comparison_table
    args = parse_args()
    device = select_device(args.device)
    model, scaler, ck = load_checkpoint(args.base_ckpt, device)
    require_general_checkpoint(ck)
    from Modelli.experiment_manifest import guard_calibration_stage
    guard_calibration_stage(ck)
    if ck["code"]["code_sha256"] != code_identity()["code_sha256"]:
        raise ValueError("Codice cambiato dal fit generale: ricreare il checkpoint con A.5.1b.")
    reserved = ck["provenance"].get("calibration_reserved")
    if not reserved:
        raise ValueError("Checkpoint senza reservation: riaddestrare con --calibration-fraction.")
    selection, cal = reconstruct_validation(scaler, ck["args"], ck["provenance"]["validation"], reserved)
    bundles = []
    for split, ds in cal.items():
        r = evaluate_model(model, make_loader(ds, args.batch), scaler=scaler, device=device,
                           split_name=split, return_predictions=True)
        bundles.append(r["predictions"])
    joined = {key: np.concatenate([b[key] for b in bundles], axis=0)
              for key in ("y_pred", "y_true", "target_valid", "sample_ids")}
    if len(set(joined["sample_ids"])) != len(joined["sample_ids"]):
        raise ValueError("ID duplicati nella calibration.")
    k, counts = fit_interval_scale(joined)
    raw = torch.as_tensor(joined["y_pred"], device=device)
    adjusted = scale_intervals(raw, k).cpu().numpy()
    valid = joined["target_valid"].astype(bool)
    def coverage(pred):
        inside = (joined["y_true"] >= pred[..., 0]) & (joined["y_true"] <= pred[..., 2]) & valid
        return (inside.sum((0, 1)) / valid.sum((0, 1))).tolist()
    record = {"scheme": SCHEME, "scale": "raw", "nominal": NOMINAL,
              "target_names": list(TARGET_NAMES), "quantiles": list(QUANTILES),
              "factors": k, "n_valid": counts, "fit": reserved,
              "coverage_fit_before": coverage(joined["y_pred"]), "coverage_fit_after": coverage(adjusted),
              "parent_sha256": file_sha256(args.base_ckpt),
              "assessment_note": "Selection gia' usata per early stopping: report descrittivo, non indipendente."}
    out = safe_run_dir(args.run_dir, None)
    calibrated_ck = dict(ck, calibration=record)
    path = out / "calibrated.pt"
    torch.save(calibrated_ck, path)
    calibrated, _, _ = load_checkpoint(path, device)
    (out / "calibration.json").write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
    reports = []
    for role, datasets in (("calibration_fit", cal), ("selection_diagnostic", selection)):
        for split, ds in datasets.items():
            loader = make_loader(ds, args.batch)
            for name, m, cpath, c in ((ck["name"], model, args.base_ckpt, ck),
                                     (ck["name"]+"_calibrated", calibrated, path, calibrated_ck)):
                reports.append(evaluate_and_save(m, loader, scaler, device, f"{split}_{role}", out,
                                                 name=name, checkpoint=checkpoint_info(cpath, c)))
    build_comparison_table(reports, save_csv_path=out / "comparison.csv")
    print("Calibration empirica:", json.dumps(record, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
