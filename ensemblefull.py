"""Ensemble completo delle cinque famiglie neurali, calibrato sulla meta' riservata della validation.


Scelta dei membri (una sola regola, fissata prima di vedere la calibration):
per ogni famiglia il run seed 42 delle fasi M1-M4 con la WIS migliore sulla
selection (`run_scores.csv`). Con la campagna 20261212 risultano:
    cnn_grud    M3/C_H3  (= freeze/cnn_grud.pt)
    gru_compact M3/G_H1  (= freeze/gru_compact.pt)
    tft         M2/A2    (no_attention)
    tcn_delay   M2/A5    (contrastive_aux)
    tsmixer     M1/M
I quantili raw dei cinque membri sono mediati con pesi uniformi (1/5). Sull'ensemble
si stimano poi i fattori di allargamento degli intervalli, con lo stesso
`fit_interval_scale` del protocollo, sulle finestre di calibration escluse dal
training di tutti i run M1-M4.

Output (default `checkpoints_ensemblefull/`), direttamente utilizzabile da run_evaluation.py:
    <famiglia>.pt                  i cinque membri non calibrati (copie verificate)
    ensemble_calibration.json      membri, pesi, sha256, fattori (nome endpoint: ensemblefull)
    ensemblefull_metrics.csv       metriche su selection e calibration (membri, ensemble a 2 e a 5)
    ensemblefull_predictions.npz   predizioni raw e calibrate su selection/calibration

"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

NAME = "ensemblefull"
CAMPAIGN_DIR = PROJECT_ROOT / "protocollo_20261212_092111"
OUTPUT_DIR = PROJECT_ROOT / "checkpoints_ensemblefull"
STAGES = ("M1", "M2", "M3", "M4")
SEED = 42
N_FAMILIES = 5
FINALISTS_2 = ("cnn_grud", "gru_compact")  # riferimento: ensemble congelato a due membri


def fail(msg: str):
    raise SystemExit(f"ERRORE: {msg}")


def select_members(campaign: Path) -> pd.DataFrame:
    """Miglior run seed 42 per famiglia (WIS selection minima) tra M1-M4."""
    scores = pd.read_csv(campaign / "campagna" / "run_scores.csv")
    s = scores[scores["stage"].isin(STAGES) & (scores["seed"] == SEED)]
    best = s.loc[s.groupby("model")["wis_val"].idxmin()].sort_values("model").reset_index(drop=True)
    if len(best) != N_FAMILIES:
        fail(f"Attese {N_FAMILIES} famiglie in run_scores.csv, trovate {sorted(best['model'])}.")
    paths = []
    for row in best.itertuples():
        run_dir = campaign / "campagna" / row.stage / row.run_id
        found = sorted(run_dir.glob("attempt_*/run/best.pt"))
        if len(found) != 1:
            fail(f"{row.stage}/{row.run_id}: atteso un solo best.pt, trovati {len(found)}.")
        paths.append(found[0])
    best["checkpoint"] = paths
    return best


def main(argv=None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--campaign", type=Path, default=CAMPAIGN_DIR)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch", type=int, default=128)
    a = parser.parse_args(argv)

    import torch
    from src.config import QUANTILES, TARGET_NAMES
    from src.core.artifacts import sha256
    from src.core.runtime import select_device
    from src.modeling.calibration import NOMINAL, SCHEME, fit_interval_scale, scale_intervals
    from src.modeling.ensemble import SCHEME as ENSEMBLE_SCHEME, combine_raw_predictions, validate_weights
    from src.modeling.training import load_checkpoint
    from src.preprocessing.scaler import ArcsinhScaler
    from src.protocol import final_protocol as f
    from src.protocol.experiment_manifest import load_manifest, verify_metadata_snapshot
    from src.protocol.final_workflow import evaluate_neural, internal_datasets, metric_rows, population

    campaign = a.campaign.resolve()
    out = a.out.resolve()
    if out.exists():
        fail(f"{out} esiste gia': scegliere un'altra --out per non sovrascrivere un rilascio precedente.")

    # --- Membri, scaler e manifest ------------------------------------------------------------
    members = select_members(campaign)
    print("Membri dell'ensemble (miglior WIS selection seed 42, M1-M4):")
    for r in members.itertuples():
        print(f"  {r.model:12s} {r.stage}/{r.run_id:6s} ablation={r.ablation:16s} WIS sel={r.wis_val:.6f}")

    manifest = load_manifest()
    verify_metadata_snapshot(manifest)
    scaler = ArcsinhScaler.from_json(campaign / "freeze" / "scaler.json")
    if scaler.source != "fit_only" or scaler.provenance["fit_id_sha256"] != manifest["scaler_fit_id_sha256"]:
        fail("Scaler del freeze diverso da quello fit-only del manifest.")
    device = select_device(a.device)
    cal_part = manifest["partitions"]["calibration"]

    models, reserved = {}, None
    for r in members.itertuples():
        model, ms, ck = load_checkpoint(r.checkpoint, device)
        if ck["name"] != r.model or ck["args"].get("ablation", "none") != r.ablation:
            fail(f"{r.checkpoint}: contenuto ({ck['name']}, {ck['args'].get('ablation')}) diverso da run_scores.csv.")
        if ck.get("calibration") is not None:
            fail(f"{r.checkpoint}: il membro deve essere non calibrato.")
        if ms.to_dict() != scaler.to_dict():
            fail(f"{r.checkpoint}: scaler diverso da quello del freeze.")
        res = ck["provenance"].get("calibration_reserved")
        if reserved is None:
            reserved = res
        if not res or res != reserved:
            fail(f"{r.checkpoint}: finestre di calibration riservate diverse dagli altri membri.")
        tv = res["train_val"]
        if tv["ids_sha256"] != cal_part["ids_sha256"] or tv["n_windows"] != cal_part["n_windows"]:
            fail(f"{r.checkpoint}: la calibration riservata non coincide con quella del manifest.")
        models[r.model] = model
    names = sorted(models)

    # --- Popolazioni interne (selection e calibration) ----------------------------------------
    datasets = internal_datasets(scaler, manifest)
    pops = {role: population(ds, ("train_val",)) for role, ds in datasets.items()}
    for role, p in pops.items():
        exp = f.expected_provenance(manifest, role)
        exp.pop("areas", None)
        if p["provenance"] != exp:
            fail(f"Popolazione {role} non conforme al manifest.")

    raw = {}
    for name in names:
        print(f"Predizione {name} ...")
        raw[name] = {role: evaluate_neural(models[name], ds, scaler, device, a.batch, pops[role])
                     for role, ds in datasets.items()}
    del models

    # --- Ensemble a 5 e calibrazione ----------------------------------------------------------
    weights = list(validate_weights(len(names)))
    ens = {role: combine_raw_predictions([raw[m][role] for m in names], weights) for role in datasets}
    cal = pops["calibration"]
    factors, counts = fit_interval_scale(dict(y_pred=ens["calibration"], y_true=cal["y"], target_valid=cal["valid"]))
    ens_cal = {role: scale_intervals(torch.as_tensor(p), factors).numpy() for role, p in ens.items()}

    # Riferimento: ensemble congelato a due membri, ricostruito con la stessa procedura.
    w2 = list(validate_weights(2))
    ens2 = {role: combine_raw_predictions([raw[m][role] for m in FINALISTS_2], w2) for role in datasets}
    f2, _ = fit_interval_scale(dict(y_pred=ens2["calibration"], y_true=cal["y"], target_valid=cal["valid"]))
    ens2_cal = {role: scale_intervals(torch.as_tensor(p), f2).numpy() for role, p in ens2.items()}

    # --- Rilascio -----------------------------------------------------------------------------
    out.mkdir(parents=True)
    member_sha = {}
    for r in members.itertuples():
        target = out / f"{r.model}.pt"
        shutil.copy2(r.checkpoint, target)
        member_sha[r.model] = sha256(target)
        if member_sha[r.model] != sha256(r.checkpoint):
            fail(f"Copia di {r.checkpoint} corrotta.")

    record = dict(
        name=NAME, scheme=SCHEME, ensemble_scheme=ENSEMBLE_SCHEME, scale="raw", nominal=NOMINAL,
        target_names=list(TARGET_NAMES), quantiles=list(QUANTILES),
        members=names, weights=weights, member_sha256=member_sha,
        member_runs={r.model: f"{r.stage}/{r.run_id}" for r in members.itertuples()},
        factors=factors, n_valid=counts,
        fit={"train_val": f.expected_provenance(manifest, "calibration")},
        selection_rule=f"min wis_val per famiglia, seed {SEED}, stage {'/'.join(STAGES)}",
        campaign=str(campaign),
        assessment_note=("Analisi aggiuntiva post-freeze: l'endpoint designato resta ensemble_calibrated "
                         "(2 finalisti). Calibration in-sample sulla meta' riservata della validation."),
    )
    (out / "ensemble_calibration.json").write_text(json.dumps(record, indent=2), encoding="utf-8")

    rows, exported = [], {}
    for role, p in pops.items():
        exported[f"{role}__ids"] = p["ids"]
        forecasts = {**{m: raw[m][role] for m in names},
                     "ensemble2": ens2[role], "ensemble2_calibrated": ens2_cal[role],
                     NAME: ens[role], f"{NAME}_calibrated": ens_cal[role]}
        for name, pred in forecasts.items():
            exported[f"{role}__{name}"] = pred
            rr, _ = metric_rows(p, pred, name, role)
            rows.extend(rr)
    table = pd.DataFrame(rows)
    table.to_csv(out / f"{NAME}_metrics.csv", index=False)
    np.savez_compressed(out / f"{NAME}_predictions.npz", **exported)

    overall = table[table["level"] == "overall"]
    cols = [c for c in ("model", "split", "mae", "wis", "crps", "coverage", "interval_width") if c in overall]
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print("\n" + overall[cols].to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    print(f"\nFattori {NAME}_calibrated: {factors}   (ensemble a 2 ricostruito: {f2})")
    print(f"Rilascio in {out}")
    print(f"Test: python run_evaluation.py --checkpoint-dir \"{out}\" --model {NAME}_calibrated")
    return out


if __name__ == "__main__":
    main()
