"""Avvio interattivo del progetto: python main_interattivo.py

Menu principale con due modalita':

[1] Esperimento libero
    1. Chiede come fare il preprocessing (debug veloce, completo o personalizzato) e lo scaler.
    2. Esegue il preprocessing di TUTTE le finestre richieste e le tiene in RAM.
    3. Verifica i batch e che ogni modello accetti l'output del preprocessing.
    4. Chiede quale modello addestrare (anche piu' di uno, senza rifare il preprocessing),
       addestra e valuta sulla validation interna (selection: meta' della validation temporale,
       ~20% delle finestre delle aree crop >= 60%).
    5. All'uscita: riepilogo e classifica per WIS sulla sola validation interna.
       I test (val_id, ood_s, ood_t) NON vengono mai toccati qui, per evitare data snooping:
       si usano una sola volta sui finalisti congelati, con il protocollo completo.
    Risultati in risultati_addestramento/sessione_<data_ora>/.

[2] Protocollo completo
    Coordina run_campaign.py (init, M0–M4, ratifica WIS, verifica e approvazione) e
    src/scripts/final_protocol.py (freeze, calibrate) come sottoprocessi. Si ferma
    quando serve l'approvazione del gruppo e riprende da dove era rimasto.
    A checkpoint pronti chiede se andare avanti con i test tramite run_evaluation.py
    (dataset di test indicato da chi lancia); poi, con una scelta separata, se fare i test
    ufficiali (val_id, ood_s, ood_t) oppure uscire: la campagna da sola non li lancia mai.
    Restano disponibili anche dalla CLI del Final Protocol (evaluate --execute-official).
    Risultati in risultati_addestramento/protocollo_<data_ora>/.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")

try:
    import numpy as np
    import torch
except ImportError as exc:  # messaggio chiaro invece di un traceback
    sys.exit(f"Dipendenza mancante ({exc.name}). Installa i requisiti: pip install -r requirements.txt")

from src.config import DATA_DIR, FEATURE_NAMES, PROJECT_ROOT
from src.preprocessing.dataset import GreenEarthNetDataset
from src.evaluation.baselines import DeterministicPersistenceBaseline, ProbabilisticPersistenceBaseline
from src.evaluation.evaluator import build_comparison_table, load_evaluation_report
from src.evaluation.evaluator import DEFAULT_SUMMARY_METRICS
from src.evaluation.exploratory import (
    SUMMARY_SCHEMA as EXPLORATORY_SUMMARY_SCHEMA, comparison_by_run, rank_by_run, run_recipe,
)
from src.evaluation.ridge import ALPHA
from src.preprocessing.contracts import dataset_indices, make_loader, model_inputs, validate_output
from src.core.artifacts import read_json as leggi_json
from src.core.artifacts import sha256
from src.core.runtime import run_child, select_device, set_seed
from src.preprocessing.batch_validation import verify_batch
from src.evaluation.service import evaluate_and_save
from src.modeling.checkpoints import checkpoint_info
from src.protocol.inputs import prepare_scaler
from src.protocol.campaign_gates import ensure_wis_ratification
from src.modeling.training import fit_model, observed_vi_mean
from src.modeling.registry import AVAILABLE_MODELS as MODELS, load_model_module
from src.protocol.advanced_protocol import sample_subset, provenance_with_areas
from src.protocol.experiment_manifest import (MANIFEST_PATH, MANIFEST_SHA256, SUBSET_SEED,
                                         check_partition, split_fixed_validation)

RESULTS_ROOT = PROJECT_ROOT / "risultati_addestramento"
INTERNAL = ("train_val",)
VAL_BATCH = 128
# WIS non e' tra le metriche di default della tabella di confronto.
METRICHE = tuple(dict.fromkeys((*DEFAULT_SUMMARY_METRICS, "wis")))
DESCRIZIONI_MODELLI = {
    "cnn_grud": "CNN sul meteo + GRU-D sugli indici (gestisce i dati mancanti con decadimento)",
    "tft": "Temporal Fusion Transformer (attention sulle sequenze)",
    "gru_compact": "GRU compatta sui soli passi clear-sky (il modello piu' leggero)",
    "tsmixer": "TSMixer (All-MLP Time & Feature Mixer causale sui passi compatti)",
    "tcn_delay": "TCN causale con ritardi apprendibili (DCLS) sul giornaliero: impara dopo quanti giorni meteo -> indici",
}


# --------------------------------------------------------------------------- input

def titolo(testo):
    print("\n" + "=" * 70 + f"\n {testo}\n" + "=" * 70, flush=True)


def scegli(domanda, opzioni, default=1, zero=None):
    """opzioni: lista di (etichetta, descrizione). Ritorna l'indice 0-based scelto.

    Con zero="testo" compare anche l'opzione [0]; se scelta, ritorna -1.
    """
    print(f"\n{domanda}")
    for i, (label, descr) in enumerate(opzioni, 1):
        print(f"  [{i}] {label}" + (f"\n      {descr}" if descr else ""))
    if zero:
        print("  " + "-" * 50 + f"\n  [0] {zero}")
    primo = 0 if zero else 1
    while True:
        raw = input(f"Scelta [{default}]: ").strip()
        if not raw:
            return default - 1
        if raw.isdigit() and primo <= int(raw) <= len(opzioni):
            return int(raw) - 1
        print(f"  Inserisci un numero tra {primo} e {len(opzioni)}.")


def chiedi(domanda, default, tipo=int, minimo=None):
    while True:
        raw = input(f"{domanda} [{default}]: ").strip()
        if not raw:
            return default
        try:
            value = tipo(raw)
        except ValueError:
            print(f"  Valore non valido (atteso {tipo.__name__}).")
            continue
        if minimo is not None and value < minimo:
            print(f"  Il valore deve essere >= {minimo}.")
            continue
        return value


def si_no(domanda, default=True):
    suffix = "S/n" if default else "s/N"
    while True:
        raw = input(f"{domanda} [{suffix}]: ").strip().lower()
        if not raw:
            return default
        if raw in ("s", "si", "y", "yes"):
            return True
        if raw in ("n", "no"):
            return False


# --------------------------------------------------------------------------- preprocessing

def stampa_fasi():
    titolo("PREPROCESSING ")
    print("""  FASE 1  Scaler: normalizzazione arcsinh stimata SOLO sulle finestre di fit
          (nessuna informazione da validation o test).
  FASE 2  Lettura dei .npz grezzi del train, controllo dei metadati e del manifest
          delle partizioni (fit / selection / calibration riservata).
  FASE 3  Preprocessing di ogni finestra (maschere, arcsinh, forward fill del meteo
          continuo, posizioni clear-sky) e salvataggio in RAM.
  FASE 4  Verifica dei batch e prova di ogni modello su un batch reale.""")


def configura_preprocessing():
    stampa_fasi()
    modo = scegli("Quale preprocessing vuoi eseguire?", [
        ("Debug veloce", "128 finestre di fit e 32 per ciascuna validation. Pochi minuti: serve a provare che tutto funziona."),
        ("Completo esplorativo", "Fit e selection integrali del manifest. Richiede diversi GB di RAM."),
        ("Personalizzato", "Scegli tu quante finestre di fit usare (le validation ne useranno 1/4)."),
    ])
    if modo == 0:
        limit = 128
    elif modo == 1:
        limit = 0
    else:
        limit = chiedi("Numero di finestre di fit (0 = tutte)", 1024, int, minimo=0)
        if limit in (1, 2):
            print("  Minimo 3 finestre: imposto 3.")
            limit = 3
    sc = scegli("Scaler (normalizzazione):", [
        ("Calcola un nuovo scaler dal fit", "Consigliato la prima volta; viene salvato nella cartella della sessione."),
        ("Carica uno scaler esistente", "File JSON creato prima (es. runs/scaler_fit_only.json)."),
    ])
    scaler_path = None
    if sc == 1:
        while True:
            p = Path(input("Percorso del file scaler JSON: ").strip().strip('"')).expanduser()
            if p.is_file():
                scaler_path = p
                break
            print("  File non trovato.")
    devices = [("auto", "CUDA se disponibile, altrimenti MPS/CPU"), ("cpu", "")]
    if torch.cuda.is_available():
        devices.append(("cuda", torch.cuda.get_device_name(0)))
    if torch.backends.mps.is_available():
        devices.append(("mps", "Apple Silicon"))
    device = devices[scegli("Su quale dispositivo addestrare?", devices)][0]
    return limit, scaler_path, device


def memoria_cache(datasets):
    total, seen = 0, set()
    for ds in datasets:
        root, _ = dataset_indices(ds)
        if id(root) in seen:
            continue
        seen.add(id(root))
        for item in root._cache.values():
            total += sum(v.nbytes for v in item.values() if isinstance(v, np.ndarray))
    return total


def precalcola(ds, nome):
    """Esegue il preprocessing di ogni finestra: il Dataset la conserva nella cache RAM."""
    root, ids = dataset_indices(ds)
    n, t0, step = len(ids), time.perf_counter(), max(1, len(ids) // 50)
    for k, i in enumerate(ids, 1):
        root[i]
        if k % step == 0 or k == n:
            el = time.perf_counter() - t0
            eta = el / k * (n - k)
            print(f"\r  {nome:12s} {k:>7d}/{n} finestre  ({100*k/n:5.1f}%)  {el:6.0f}s  ETA {eta:5.0f}s",
                  end="", flush=True)
    print(flush=True)


def esegui_preprocessing(limit, scaler_path, sessione):
    titolo("FASE 1 - Scaler")
    scaler, manifest = prepare_scaler(scaler_path)  # verifica anche lo snapshot dei metadati
    scaler.to_json(sessione / "scaler.json")
    print("  Scaler fit-only pronto e verificato con il manifest:", sessione / "scaler.json")

    titolo("FASE 2 - Dati grezzi e partizioni")
    full_train = GreenEarthNetDataset(split="train", scaler=scaler, climate_dropout_prob=0,
                                      weather_dropout_prob=0, cache_in_ram=True)
    check_partition(full_train, manifest, "fit")
    train = sample_subset(full_train, limit, SUBSET_SEED)
    print(f"  fit: {len(train)} finestre (su {len(full_train)} disponibili)")
    val_limit = max(1, limit // 4) if limit else 0
    vals, reserved = {}, {}
    for s in INTERNAL:
        full = GreenEarthNetDataset(split=s, scaler=scaler, climate_dropout_prob=0,
                                    weather_dropout_prob=0, cache_in_ram=True)
        sel, cal = split_fixed_validation(full, manifest)
        vals[s] = sample_subset(sel, val_limit, SUBSET_SEED)
        # La calibration e' solo registrata (ID e aree), mai preprocessata ne' letta.
        reserved[s] = provenance_with_areas(sample_subset(cal, val_limit, SUBSET_SEED))
        print(f"  {s}: {len(vals[s])} finestre di selection; {reserved[s]['n_windows']} riservate alla calibration")

    titolo("FASE 3 - Preprocessing in RAM")
    t0 = time.perf_counter()
    precalcola(train, "fit")
    for s, ds in vals.items():
        precalcola(ds, s)
    mb = memoria_cache([train, *vals.values()]) / 2**20
    print(f"  Completato in {time.perf_counter()-t0:.0f}s, circa {mb:.0f} MB in memoria.")
    return dict(scaler=scaler, train=train, vals=vals, reserved=reserved, limit=limit)


def argomenti(nome, dati, device, run_dir, **override):
    """Stessa ricetta che src/scripts/train.py costruirebbe da riga di comando."""
    module = load_model_module(nome)
    ap = argparse.ArgumentParser(add_help=False)
    module.build_parser(ap)
    args = ap.parse_args([])
    args.ckpt = None
    vars(args).update(
        model=nome, ablation="none", fixed_budget=False, mode="train", split=None, data_dir=None,
        run_dir=str(run_dir), device=device, val_batch=VAL_BATCH, num_workers=0,
        scaler_path=str(run_dir.parent / "scaler.json"), val_reduction="equal", fixed_manifest=True,
        run_scope="exploratory", calibration_fraction=0., baselines=False, plots=True, official_final=False,
        manifest_sha256=MANIFEST_SHA256, subset_seed=SUBSET_SEED, limit=dati["limit"])
    vars(args).update(override)
    return args


def verifica_compatibilita(dati, device):
    titolo("FASE 4 - Verifica batch e modelli")
    for nome, ds in (("fit", dati["train"]), *dati["vals"].items()):
        batch = next(iter(make_loader(ds, min(8, len(ds)), seed=SUBSET_SEED)))
        verify_batch(batch)
        print(f"  batch {nome}: forme, maschere, padding e target OK")
    batch = next(iter(make_loader(dati["train"], min(8, len(dati["train"])), seed=SUBSET_SEED)))
    vi_mean = observed_vi_mean(sample_subset(dati["train"], min(256, len(dati["train"])), SUBSET_SEED))
    ok = []
    for nome in MODELS:
        try:
            module = load_model_module(nome)
            hp = vars(argomenti(nome, dati, str(device), Path("check")))
            model = module.build_model(list(FEATURE_NAMES), dati["scaler"], hp).to(device)
            if module.NAME == "cnn_grud":
                model.set_vi_mean(vi_mean.to(device))
            model.eval()
            with torch.no_grad():
                pred = model(model_inputs(batch, device))
            validate_output(pred, batch["history_seq"].shape[0])
            n = sum(p.numel() for p in model.parameters())
            print(f"  {nome:12s} OK  output {tuple(pred.shape)}, {n:,} parametri")
            ok.append(nome)
        except Exception as exc:  # un modello rotto non blocca gli altri
            print(f"  {nome:12s} ERRORE: {type(exc).__name__}: {exc}")
    if not ok:
        raise SystemExit("Nessun modello accetta il preprocessing: controlla gli errori sopra.")
    return ok


# --------------------------------------------------------------------------- training

def valuta_baseline(dati, device, sessione):
    """Persistenza deterministica e probabilistica: riferimento comune a tutti i modelli."""
    out = sessione / "baseline"
    out.mkdir()
    fb = dati["scaler"].target_mean.tolist()
    prob = ProbabilisticPersistenceBaseline(fallback_values=fb).fit(
        make_loader(dati["train"], VAL_BATCH, seed=SUBSET_SEED))
    prob.save(out / "persistence_prob.json")
    models = {"persistence": DeterministicPersistenceBaseline(fallback_values=fb), "persistence_prob": prob}
    loaders = {s: make_loader(ds, VAL_BATCH, seed=SUBSET_SEED) for s, ds in dati["vals"].items()}
    return [evaluate_and_save(m, loader, dati["scaler"], device, s, out, name=n)
            for s, loader in loaders.items() for n, m in models.items()]


def configura_iperparametri(nome, dati, device, run_dir):
    args = argomenti(nome, dati, str(device), run_dir)
    print(f"\nIperparametri di {nome} (Invio = valore di default):")
    args.epochs = chiedi("  Epoche massime", args.epochs, int, minimo=1)
    args.batch = chiedi("  Batch size", args.batch, int, minimo=1)
    args.lr = chiedi("  Learning rate", args.lr, float, minimo=0)
    args.seed = chiedi("  Seed", args.seed, int, minimo=0)
    if nome == "tcn_delay":
        args.max_delay = chiedi("  Ritardo massimo per strato (giorni)", args.max_delay, int, minimo=1)
        if not si_no("  Ritardi apprendibili? (No = ablation fixed_delays, griglia fissa)", True):
            args.ablation = "fixed_delays"
    return args


def chiedi_confronto_contrastivo(args):
    """TCN-Delay: offre di addestrare anche la variante contrastive_aux con la stessa ricetta."""
    if args.model != "tcn_delay" or args.ablation != "none":
        return False  # un solo intervento per ricetta: niente combinazioni con fixed_delays
    from src.modeling.models.tcn_delay import CONTRASTIVE_LAMBDA, CONTRASTIVE_DIM, CONTRASTIVE_TAU
    print("\n  Variante contrastive_aux (ricetta A5 di M2): stessa rete, stessi iperparametri e seed,\n"
          f"  loss = pinball + {CONTRASTIVE_LAMBDA} * InfoNCE (meteo ai giorni target <-> variazione degli indici,\n"
          f"  spazio comune {CONTRASTIVE_DIM}, temperatura iniziale {CONTRASTIVE_TAU}; non sono negativi le finestre\n"
          "  della stessa area con periodo sovrapposto).\n"
          "  I target entrano solo nella loss di training; la validation resta la sola pinball.")
    return si_no("  Vuoi addestrare anche la variante e confrontarla con il riferimento?", False)


def confronta_varianti(sessione, reports, runs):
    """Stampa riferimento vs contrastive_aux sulla selection interna (WIS piu' basso e' meglio)."""
    df = comparison_by_run(reports, runs, section="overall", metrics=METRICHE)
    df = df[df["run_id"].isin([r["run_id"] for r in runs])]
    cols = [c for c in ("run_id", "model", "split", "mae", "rmse", "wis", "crps", "picp", "mpiw") if c in df.columns]
    titolo("CONFRONTO TCN-Delay: riferimento vs contrastive_aux (selection interna)")
    import pandas as pd
    with pd.option_context("display.width", 140, "display.max_columns", 20, "display.float_format", "{:.4f}".format):
        print(df[cols].to_string(index=False))
    if "wis" in df.columns and len(df) == 2:
        ref, var = (df[df["run_id"] == r["run_id"]]["wis"].iloc[0] for r in runs)
        gain = (ref - var) / ref if ref > 0 else float("nan")
        esito = ("supera" if gain >= 0.01 else "NON supera")
        print(f"\n  WIS riferimento {ref:.4f}, variante {var:.4f}: guadagno relativo {100*gain:+.2f}%"
              f" -> {esito} la soglia di promozione M2 (1%).")
        print("  Indicativo: nel protocollo completo decide M2 sul fit intero, con budget fisso di 8 epoche.")
    df.to_csv(sessione / "confronto_tcn_contrastive.csv", index=False)
    print(f"  Salvato in {sessione / 'confronto_tcn_contrastive.csv'}")


def nuova_cartella(sessione, nome):
    run_dir = sessione / nome
    k = 2
    while run_dir.exists():  # stesso modello addestrato piu' volte nella sessione
        run_dir = sessione / f"{nome}_{k}"
        k += 1
    return run_dir


def addestra(nome, dati, device, sessione, baseline_reports, chiedi_hp=True, args=None):
    if args is None:
        run_dir = nuova_cartella(sessione, nome)
        args = (configura_iperparametri(nome, dati, device, run_dir) if chiedi_hp
                else argomenti(nome, dati, str(device), run_dir))
    run_dir = Path(args.run_dir)
    run_dir.mkdir()
    dati["scaler"].to_json(run_dir / "scaler.json")
    (run_dir / "split_manifest.json").write_bytes(MANIFEST_PATH.read_bytes())
    (run_dir / "calibration_reserved.json").write_text(json.dumps(dati["reserved"], indent=2), encoding="utf-8")
    titolo(f"TRAINING {nome}  ->  {run_dir}")
    set_seed(args.seed)
    tr = make_loader(dati["train"], args.batch, shuffle=True, seed=args.seed)
    va = {s: make_loader(ds, VAL_BATCH, seed=args.seed) for s, ds in dati["vals"].items()}
    t0 = time.perf_counter()
    model, scaler, ck = fit_model(load_model_module(nome), args, tr, va, dati["scaler"], device, run_dir,
                                  calibration_reserved=dati["reserved"])
    secondi = time.perf_counter() - t0
    info = checkpoint_info(run_dir / "best.pt", ck)
    etichetta = nome if args.ablation == "none" else f"{nome}_{args.ablation}"
    reports = [evaluate_and_save(model, loader, scaler, device, s, run_dir, name=etichetta,
                                 plots=args.plots, checkpoint=info) for s, loader in va.items()]
    build_comparison_table(reports + baseline_reports, metrics=METRICHE, save_csv_path=run_dir / "comparison.csv")
    build_comparison_table(reports + baseline_reports, section="macro_overall", metrics=METRICHE,
                           save_csv_path=run_dir / "comparison_macro.csv")
    if hasattr(model, "learned_delays"):
        salva_ritardi(model, run_dir)
    print(f"\n  {etichetta}: best epoch {ck['epoch']}, training {secondi:.0f}s. File in {run_dir}")
    run = run_recipe(run_dir.name, ck["args"], fit=ck["provenance"]["train"],
                     selection=ck["provenance"]["validation"], scaler_sha256=sha256(run_dir / "scaler.json"),
                     checkpoint_sha256=info["sha256"])
    return reports, dict(run, modello=etichetta, cartella=str(run_dir), best_epoch=ck["epoch"],
                         secondi_training=round(secondi, 1), epoche=args.epochs, batch=args.batch,
                         lr=args.lr, seed=args.seed)


def salva_ritardi(model, run_dir):
    """TCN-Delay: ritardi appresi nel primo strato, per variabile (descrittivi, non causali)."""
    ritardi = model.learned_delays()
    (run_dir / "learned_delays.json").write_text(json.dumps(ritardi, indent=2), encoding="utf-8")
    print("\n  Ritardi appresi (picco del kernel del primo strato, giorni):")
    for var in FEATURE_NAMES[:8]:
        r = ritardi[var]
        print(f"    {var:18s} picco {r['peak_delay_days']:3d}  tap principali: "
              + ", ".join(f"{d:.1f}" for d, _ in r["taps"][:3]))
    print(f"  Dettaglio completo in {run_dir / 'learned_delays.json'}")


def addestra_ridge(dati, sessione):
    """Ridge rilegge i dati da solo (script esistente), non usa la cache in RAM."""
    out = sessione / "ridge"
    titolo(f"RIDGE (baseline lineare)  ->  {out}")
    cmd = [sys.executable, "-m", "src.scripts.run_ridge", "--scaler-path", str(sessione / "scaler.json"),
           "--run-dir", str(out), "--limit", str(dati["limit"])]
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)
    reports = [load_evaluation_report(p) for p in sorted(out.glob("*_metrics.json"))]
    state = leggi_json(out / "session.json")
    metadata = [report["metadata"] for report in reports]
    run = run_recipe(out.name, dict(model="ridge", alpha=ALPHA, limit=state["limit"],
                                    subset_seed=state["subset_seed"], manifest_sha256=state["manifest_sha256"]),
                     fit=metadata[0]["baseline_fit"], selection={m["split"]: m["data"] for m in metadata},
                     scaler_sha256=state["scaler_sha256"], checkpoint_sha256=state["checkpoint_sha256"])
    return reports, dict(run, modello="ridge", cartella=str(out))


# --------------------------------------------------------------------------- main

def salva_confronto(sessione, reports, runs, config):
    """Aggiorna confronto_modelli(_macro).csv e sessione.json. Chiamata dopo la baseline e dopo
    ogni modello: i file esistono e sono aggiornati anche se la sessione viene interrotta."""
    df = comparison_by_run(reports, runs, section="overall", metrics=METRICHE)
    df.to_csv(sessione / "confronto_modelli.csv", index=False)
    macro = comparison_by_run(reports, runs, section="macro_overall", metrics=METRICHE)
    macro.to_csv(sessione / "confronto_modelli_macro.csv", index=False)
    (sessione / "sessione.json").write_text(json.dumps(dict(config, schema=EXPLORATORY_SUMMARY_SCHEMA, run=runs), indent=2, default=str),
                                            encoding="utf-8")
    return df


def riepilogo(sessione, reports, runs, config):
    titolo("RISULTATI (validation interna, WIS piu' basso e' meglio)")
    df = salva_confronto(sessione, reports, runs, config)
    cols = [c for c in ("run_id", "model", "split", "n_windows_population", "n_windows_evaluated",
                        "n_valid", "mae", "rmse", "mase", "wis", "crps", "picp", "mpiw")
            if c in df.columns]
    import pandas as pd
    with pd.option_context("display.width", 140, "display.max_columns", 20, "display.float_format", "{:.4f}".format):
        print(df[cols].to_string(index=False))
        if "wis" in df.columns:
            print("\nClassifica per run (WIS sulla selection interna):")
            for row in rank_by_run(df).itertuples():
                print(f"  {row.split}  {row.run_id:24s}  {row.model:28s} {row.wis:.4f}")
    print(f"\nTutto salvato in: {sessione}")
    print("  confronto_modelli.csv, sessione.json, scaler.json, baseline/ e una cartella per modello")
    print("  (best.pt, history.json, *_metrics.json/.csv, *_predictions.npz, plots/).")


def esperimento_libero():
    # CICLO ESTERNO (Fase 1): preprocessing. Ogni preprocessing apre una nuova sessione,
    # perche' modelli addestrati su dati diversi non sono confrontabili tra loro.
    while True:
        limit, scaler_path, device_name = configura_preprocessing()
        device = select_device(device_name)
        sessione = RESULTS_ROOT / datetime.now().strftime("sessione_%Y%m%d_%H%M%S")
        sessione.mkdir(parents=True)
        print(f"\n  Cartella risultati: {sessione}\n  Dispositivo: {device}")
        config = dict(creata=datetime.now().isoformat(timespec="seconds"), limit=limit, debug=bool(limit),
                      device=str(device), scaler_sorgente=str(scaler_path) if scaler_path else "nuovo (fit-only)",
                      manifest_sha256=MANIFEST_SHA256, run_scope="exploratory")

        dati = esegui_preprocessing(limit, scaler_path, sessione)
        modelli_ok = verifica_compatibilita(dati, device)
        print("\n  Calcolo delle baseline di persistenza (riferimento per tutti i modelli)...")
        baseline_reports = valuta_baseline(dati, device, sessione)
        salva_confronto(sessione, baseline_reports, [], config)

        # CICLO INTERNO (Fase 2): menu dei modelli, il preprocessing resta in memoria.
        reports, runs = list(baseline_reports), []
        while True:
            titolo("SCELTA DEL MODELLO (il preprocessing resta in memoria)")
            opzioni = [(m, DESCRIZIONI_MODELLI.get(m, "")) for m in modelli_ok]
            opzioni += [("Tutti i modelli neurali", "Addestra in sequenza " + ", ".join(modelli_ok) + " con gli iperparametri di default."),
                        ("Ridge", "Baseline lineare sugli indici storici (rilegge i dati dal disco)."),
                        ("Torna al preprocessing", "Salva i risultati di questa sessione e rifai il preprocessing con altre opzioni.")]
            scelta = scegli("Quale modello vuoi addestrare?", opzioni, zero="Esci e salva i risultati")
            if scelta == -1:  # [0] esci e salva (solo validation interna, nessun test)
                riepilogo(sessione, reports, runs, config)
                print("\n  I test (val_id, ood_s, ood_t) non vengono usati in questa modalita':\n"
                      "  si valutano una sola volta sui finalisti con [2] Protocollo completo.")
                return
            if scelta == len(opzioni) - 1:  # torna alla Fase 1
                break
            def esegui(nome, funzione):
                """Un modello che fallisce non ferma gli altri; il confronto si aggiorna dopo ogni successo."""
                try:
                    r, info = funzione()
                except Exception as exc:
                    print(f"\n  ERRORE durante il training di {nome}: {type(exc).__name__}: {exc}")
                    return False
                reports.extend(r); runs.append(info)
                salva_confronto(sessione, reports, runs, config)
                return True

            try:
                if scelta < len(modelli_ok):
                    nome = modelli_ok[scelta]
                    args = configura_iperparametri(nome, dati, device, nuova_cartella(sessione, nome))
                    if chiedi_confronto_contrastivo(args):
                        # Stessa ricetta e seed: cambia solo l'intervento (pinball vs pinball + InfoNCE).
                        variante = argparse.Namespace(**vars(args))
                        variante.ablation = "contrastive_aux"
                        variante.run_dir = str(nuova_cartella(sessione, f"{nome}_contrastive_aux"))
                        prima = len(runs)
                        ok = (esegui(nome, lambda: addestra(nome, dati, device, sessione, baseline_reports, args=args))
                              and esegui(f"{nome}_contrastive_aux", lambda: addestra(
                                  nome, dati, device, sessione, baseline_reports, args=variante)))
                        if ok:
                            confronta_varianti(sessione, reports, runs[prima:])
                    else:
                        esegui(nome, lambda: addestra(nome, dati, device, sessione, baseline_reports, args=args))
                elif scelta == len(modelli_ok):
                    falliti = [nome for nome in modelli_ok if not esegui(
                        nome, lambda nome=nome: addestra(nome, dati, device, sessione, baseline_reports, chiedi_hp=False))]
                    if falliti:
                        print(f"\n  Modelli NON completati: {', '.join(falliti)} (cartelle incomplete, esclusi dal confronto).")
                    else:
                        print(f"\n  Tutti i {len(modelli_ok)} modelli completati.")
                elif (sessione / "ridge").exists():
                    print("  Ridge gia' addestrato in questa sessione.")
                else:
                    esegui("ridge", lambda: addestra_ridge(dati, sessione))
            except KeyboardInterrupt:
                print("\n  Training interrotto: torno al menu (la cartella del run resta incompleta).")

        # Torna al preprocessing: chiude la sessione corrente e libera la RAM.
        riepilogo(sessione, reports, runs, config)
        del dati, baseline_reports, reports
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        titolo("RITORNO AL PREPROCESSING")


# --------------------------------------------------------------------------- protocollo completo
# Qui il file fa solo da regista: lancia run_campaign.py e src/scripts/final_protocol.py come
# sottoprocessi, nell'ordine giusto, e legge i loro file per sapere a che punto si e'.

STAGES = ("M0", "M1", "M2", "M3", "M4")
DESCRIZIONI_STAGE = {
    "M0": "pilota: i 5 modelli (cnn_grud, tft, gru_compact, tsmixer, tcn_delay) su un sottoinsieme, per misurare i tempi",
    "M1": "i 5 modelli sul fit completo + baseline Ridge",
    "M2": "5 interventi: 4 ablation (no_decay, no_attention, no_calendar, no_future_weather) + contrastive_aux sulla TCN-Delay",
    "M3": "le 2 famiglie migliori x 3 varianti di iperparametri, con early stopping",
    "M4": "i 2 vincitori di M3 ripetuti con i seed 43 e 44 -> campaign_summary.json",
}


def lancia(*argomenti):
    """Esegue uno script del progetto come sottoprocesso, con l'output a schermo."""
    cmd = [sys.executable, *map(str, argomenti)]
    print("\n  > python " + " ".join(map(str, argomenti)) + "\n", flush=True)
    try:
        run_child(cmd, PROJECT_ROOT)
        return True
    except subprocess.CalledProcessError as exc:
        print(f"\n  Il comando e' terminato con un errore (codice {exc.returncode}). Leggi il messaggio sopra.")
    except KeyboardInterrupt:
        print("\n  Interrotto dall'utente.")
    return False


def git_pulito():
    """run_campaign e final_protocol rifiutano un progetto con modifiche non committate."""
    r = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=PROJECT_ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        print("  Impossibile leggere lo stato git: il protocollo completo richiede un repository git.")
        return False
    sporchi = r.stdout.strip().splitlines()
    if not sporchi:
        return True
    print("  Il progetto ha modifiche non committate: run_campaign/final_protocol si rifiuterebbero di partire.")
    for riga in sporchi:
        print("     " + riga)
    print("  Usa un checkout scientifico pulito. Conserva i documenti personali nella loro copia.")
    return False


def percorsi(root):
    # Cartelle separate: final_protocol rifiuta output sovrapposti alle sue sorgenti.
    return dict(root=root, config=root / "protocollo.json", scaler=root / "scaler" / "scaler_fit_only.json",
                campagna=root / "campagna", approval=root / "approvazione" / "approval.json",
                wis=root / "approvazione" / "wis.json",
                freeze=root / "freeze", calibrazione=root / "calibrazione")


def prossimo_passo(p, cfg):
    """Ricava lo stato SOLO dai file prodotti da run_campaign e final_protocol."""
    c = p["campagna"]
    if not (c / "campaign.json").is_file():
        return "init"
    stages = ("M0",) if cfg["smoke"] else STAGES
    for s in stages:
        if not (c / s / "stage.json").is_file():
            return s
    if cfg["smoke"]:
        return "verify-smoke" if not cfg.get("smoke_verificato") else "fine-smoke"
    if not (c / "campaign_summary.json").is_file():
        return "complete-summary"
    if not p["approval"].is_file():
        return "approval-template"
    if leggi_json(p["approval"]).get("decision") != "approve_selection_freeze":
        return "attesa-approvazione"
    freeze = p["freeze"]
    if not freeze.exists():
        return "freeze"
    if not (freeze / "selection.json").is_file() or not (freeze / "selection.sha256").is_file():
        return "attesa-freeze"

    marker = freeze / "calibration_started.json"
    if not marker.exists():
        return "attesa-calibrazione" if p["calibrazione"].exists() else "calibrate"

    try:
        record = leggi_json(marker)
        calibration = Path(record["calibration_dir"])
        if (not calibration.is_absolute()
                or calibration.resolve() != calibration
                or calibration.parent != p["root"].resolve()
                or not calibration.name.startswith("calibrazione")
                or record["selection_sha256"] != sha256(freeze / "selection.json")):
            return "attesa-calibrazione"

        p["calibrazione"] = calibration
        session = leggi_json(calibration / "session.json")

        if (session.get("status") == "completed"
                and (calibration / "final.json").is_file()
                and (calibration / "final.sha256").is_file()):
            return "fine"
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return "attesa-calibrazione"


def stampa_stato(p, cfg, passo):
    c = p["campagna"]
    def riga(fatto, testo):
        print(f"  [{'x' if fatto else ' '}] {testo}")
    titolo(f"PROTOCOLLO {'SMOKE (prova)' if cfg['smoke'] else 'COMPLETO'}  -  {p['root']}")
    riga((c / "campaign.json").is_file(), "init: scaler fit-only + campaign.json (run_campaign.py init)")
    for s in (("M0",) if cfg["smoke"] else STAGES):
        riga((c / s / "stage.json").is_file(), f"{s}: {DESCRIZIONI_STAGE[s]}")
    if cfg["smoke"]:
        riga(cfg.get("smoke_verificato", False), "verify: controllo della prova (run_campaign.py verify)")
        return
    riga(p["approval"].is_file(), "approval-template: crea il file di approvazione da compilare")
    riga(passo not in ("init", *STAGES, "approval-template", "attesa-approvazione"),
         "approvazione del gruppo compilata (almeno 3 nomi, motivazione, endpoint)")
    riga((p["freeze"] / "selection.json").is_file(), "freeze: congela i 2 finalisti (final_protocol.py freeze)")
    riga((p["calibrazione"] / "final.json").is_file(), "calibrate: calibrazione sulle aree riservate")
    riga(ultimo_ufficiale(p)[1] == "completed",
         "test UFFICIALI (a parte, a scelta): val_id, ood_s, ood_t (una sola volta)")


def scegli_dispositivo_esplicito():
    opz = [("cpu", "")]
    if torch.cuda.is_available():
        opz.append(("cuda", torch.cuda.get_device_name(0)))
    if torch.backends.mps.is_available():
        opz.append(("mps", "Apple Silicon"))
    return opz[scegli("Dispositivo per tutta la campagna (non si puo' cambiare dopo):", opz, default=len(opz))][0]


def passo_init(p, cfg):
    if not cfg["smoke"] and not git_pulito():
        return False
    if not p["scaler"].is_file():
        sc = scegli("Scaler fit-only per la campagna:", [
            ("Calcola un nuovo scaler", "python -m src.scripts.orchestrator --mode check --save-scaler ..."),
            ("Copia uno scaler esistente", "File JSON creato prima (es. dalla sessione di un esperimento libero)."),
        ])
        p["scaler"].parent.mkdir(parents=True, exist_ok=True)
        if sc == 0:
            if not lancia("-m", "src.scripts.orchestrator", "--mode", "check", "--save-scaler", p["scaler"], "--batch-size", "8"):
                return False
        else:
            src = Path(input("Percorso del file scaler JSON: ").strip().strip('"')).expanduser()
            if not src.is_file():
                print("  File non trovato.")
                return False
            p["scaler"].write_bytes(src.read_bytes())
    return lancia("run_campaign.py", "init", "--run-dir", p["campagna"], "--scaler-path", p["scaler"],
                  "--device", cfg["device"], "--batch", cfg["batch"], *(["--smoke"] if cfg["smoke"] else []))


def controlla_lock(p, *, phase="campagna", name=".campaign.lock"):
    lock = p[phase] / name
    if not lock.exists():
        return True
    print(f"  La sessione è bloccata da {lock}. Verifica anche i processi figli.")
    print("  Se il lock è orfano, usa python -m src.scripts.recover_session per conservarne l'evidenza.")
    return False


def passo_stage(p, cfg, stage, *, automatico=False):
    if stage != "M0":
        try:
            ensure_wis_ratification(p["campagna"])
        except (ValueError, OSError) as exc:
            print(f"  {exc}")
            return False
    if not controlla_lock(p):
        return False
    extra = [] if stage == "M0" else ["--execute-scientific"]
    if (p["campagna"] / stage).is_dir():  # un tentativo precedente e' fallito
        motivo = input(f"  {stage} ha gia' un tentativo fallito. Motivo tecnico del nuovo tentativo: ").strip()
        if not motivo:
            print("  run_campaign richiede un motivo per ripetere un tentativo.")
            return False
        extra += ["--retry-reason", motivo]
    print(f"\n  {stage}: {DESCRIZIONI_STAGE[stage]}")
    if stage != "M0" and not automatico and not si_no(f"  Avviare {stage}? Puo' richiedere ore.", True):
        return False
    return lancia("run_campaign.py", "run", "--run-dir", p["campagna"], "--stage", stage, *extra)


def passo_approval(p):
    if not lancia("run_campaign.py", "verify", "--run-dir", p["campagna"]):
        return False
    if not lancia("run_campaign.py", "approval-template", "--run-dir", p["campagna"], "--out", p["approval"]):
        return False
    return False  # ci si ferma: serve la decisione del gruppo (istruzioni stampate dal menu)


def istruzioni_approvazione(p):
    a = leggi_json(p["approval"])
    titolo("SERVE L'APPROVAZIONE DEL GRUPPO")
    print(f"""  Guardate insieme i risultati interni in {p['campagna']}
  (campaign_summary.json, selection_comparison.csv, finalist_seeds.csv), poi compilate:
     {p['approval']}
  - "decision": "approve_selection_freeze"
  - "approved_by": almeno 3 nomi diversi
  - "approved_on": la data
  - "selection_reason": perche' avete scelto quel modello
  - "conventions_confirmed": true (dopo aver controllato "conventions")
  - "designated_endpoint": uno tra {a.get('allowed_endpoints')}
  Se il gruppo ha autorizzato M5, completalo prima di avviare il freeze.
  Poi rilancia questo programma e scegli "Continua un protocollo esistente".""")


CHECKPOINT_FINALI = PROJECT_ROOT / "checkpoints_finali"


def copia_checkpoint_finali(p):
    """Copia in checkpoints_finali/ensemble/ i .pt dei 2 finalisti (seed 42, dal freeze) e
    ensemble_calibration.json (pesi e fattori dell'ensemble). Altri ensemble (es. ensemblefull/)
    restano nelle rispettive sottocartelle."""
    import shutil
    sorgenti = sorted(p["freeze"].glob("*.pt"))
    if len(sorgenti) != 2:
        print(f"  Attesi 2 checkpoint finalisti in {p['freeze']}, trovati {len(sorgenti)}.")
        return False
    record = p["calibrazione"] / "ensemble_calibration.json"
    if not record.is_file():
        print(f"  Manca {record}: completare prima la calibrazione.")
        return False
    sorgenti.append(record)
    dest = CHECKPOINT_FINALI / "ensemble"
    dest.mkdir(parents=True, exist_ok=True)
    vecchi = [f for f in dest.iterdir() if f.suffix == ".pt" or f.name == "ensemble_calibration.json"]
    if vecchi:
        print(f"  In {dest} ci sono gia': " + ", ".join(f.name for f in vecchi))
        if not si_no("  Sostituirli con quelli di questo protocollo?", False):
            return False
        for f in vecchi:
            f.unlink()
    for f in sorgenti:
        shutil.copy2(f, dest / f.name)
        print(f"  copiato {f.name} -> {dest / f.name}")
    return True


def ultimo_ufficiale(p):
    """Ultimo tentativo di valutazione ufficiale e il suo stato (None se assente)."""
    tentativi = sorted(p["calibrazione"].glob("official_attempt_*"))
    if not tentativi:
        return None, None
    s = tentativi[-1] / "session.json"
    return tentativi[-1], (leggi_json(s).get("status") if s.is_file() else None)


def mostra_risultati_ufficiali(cartella):
    import pandas as pd
    csv = cartella / "comparison.csv"
    titolo("RISULTATI UFFICIALI (val_id, ood_s, ood_t)")
    if not csv.is_file():
        print(f"  comparison.csv non trovato in {cartella}.")
        return
    df = pd.read_csv(csv)
    preferite = [c for c in ("model", "split", "kind", "mae", "rmse", "wis", "picp", "mpiw") if c in df.columns]
    with pd.option_context("display.width", 160, "display.max_columns", 30, "display.float_format", "{:.4f}".format):
        print(df[preferite or df.columns].to_string(index=False))
    print(f"\n  File completi in: {cartella}\n  (metrics.csv, area_stats.csv, paired_area_bootstrap.csv, predizioni .npz)")


def test_ufficiali(p):
    """Scelta separata dalla campagna: test ufficiali su val_id, ood_s, ood_t oppure uscita."""
    cartella, stato = ultimo_ufficiale(p)
    if stato == "completed":
        print("\n  I test ufficiali sono gia' stati eseguiti per questo protocollo.")
        mostra_risultati_ufficiali(cartella)
        return
    scelta = scegli("Vuoi fare i test UFFICIALI (val_id, ood_s, ood_t)?", [
        ("Esegui i test ufficiali", "Finalisti, ensemble, versioni calibrate e baseline. "
                                    "Si puo' fare UNA SOLA VOLTA per questo freeze."),
    ], zero="Esci")
    if scelta == -1:
        return
    if not controlla_lock(p, phase="calibrazione", name=".official.lock"):
        return
    if not si_no("  Confermi? Dopo, final_protocol blocca ogni nuova valutazione (salvo errore tecnico).", False):
        return
    extra = []
    if cartella is not None:
        motivo = input("  Il tentativo precedente non e' completo. Motivo tecnico per ripeterlo: ").strip()
        if not motivo:
            return
        extra = ["--retry-reason", motivo]
    digest = (p["calibrazione"] / "final.sha256").read_text(encoding="utf-8").strip()
    if lancia("-m", "src.scripts.final_protocol", "evaluate", "--manifest", p["calibrazione"] / "final.json",
              "--sha256", digest, "--execute-official", *extra):
        mostra_risultati_ufficiali(ultimo_ufficiale(p)[0])


def fine_campagna(p):
    """A campagna e calibrazione finite: test con run_evaluation.py, poi a parte i test ufficiali."""
    titolo("CAMPAGNA COMPLETATA: CHECKPOINT PRONTI")
    print(f"  Finalisti congelati (seed 42): {', '.join(f.name for f in sorted(p['freeze'].glob('*.pt')))}")
    print(f"  Cartella freeze:       {p['freeze']}")
    print(f"  Cartella calibrazione: {p['calibrazione']}")
    scelta = scegli("Vuoi andare avanti con i test su un dataset a scelta (run_evaluation.py)?", [
        ("Vai avanti con i test", "Copia i checkpoint in checkpoints_finali/ e lancia run_evaluation.py "
                                  "(chiede se usare l'hidden test, un percorso o il test ufficiale)."),
    ], zero="Salta")
    if scelta != -1 and copia_checkpoint_finali(p):
        lancia("run_evaluation.py", "--checkpoint-dir", CHECKPOINT_FINALI)
    test_ufficiali(p)


def esegui_passo(p, cfg, passo, *, automatico=False):
    """Ritorna True se si puo' proseguire automaticamente con il passo successivo."""
    if passo == "init":
        return passo_init(p, cfg)
    if passo == "complete-summary":
        if not controlla_lock(p):
            return False
        return lancia("run_campaign.py", "complete-summary",
                      "--run-dir", p["campagna"])
    if passo in STAGES:
        return passo_stage(p, cfg, passo, automatico=automatico)
    if passo == "verify-smoke":
        ok = lancia("run_campaign.py", "verify", "--run-dir", p["campagna"])
        if ok:
            cfg["smoke_verificato"] = True
            p["config"].write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        return ok
    if passo == "approval-template":
        return passo_approval(p)
    if passo == "attesa-approvazione":
        istruzioni_approvazione(p)
        return False
    if passo == "freeze":
        return lancia("-m", "src.scripts.final_protocol", "freeze", "--approval", p["approval"], "--run-dir", p["freeze"])
    if passo == "calibrate":
        sha = (p["freeze"] / "selection.sha256").read_text(encoding="utf-8").strip()
        return lancia("-m", "src.scripts.final_protocol", "calibrate", "--manifest", p["freeze"] / "selection.json",
                      "--sha256", sha, "--run-dir", p["calibrazione"])
    return False


def apri_protocollo():
    esistenti = sorted(d for d in RESULTS_ROOT.glob("protocollo_*") if (d / "protocollo.json").is_file())
    opz = [("Nuovo protocollo completo", "M0 -> M1–M4 -> approvazione -> freeze -> calibrazione -> test (run_evaluation.py). "
                                           "Richiede un commit pulito e molte ore di calcolo."),
           ("Nuova prova veloce (smoke)", "Solo M0 su 128 finestre con batch 8: verifica che la pipeline funzioni. "
                                           "Niente freeze ne' test.")]
    opz += [(f"Continua {d.name}", "smoke" if leggi_json(d / "protocollo.json")["smoke"] else "completo") for d in esistenti]
    scelta = scegli("Quale protocollo?", opz, zero="Torna al menu principale")
    if scelta == -1:
        return None, None
    if scelta >= 2:
        root = esistenti[scelta - 2]
        return percorsi(root), leggi_json(root / "protocollo.json")
    smoke = scelta == 1
    if not smoke and not git_pulito():
        return None, None
    device = scegli_dispositivo_esplicito()
    batch = 8 if smoke else (256, 128)[scegli("Batch size (fisso per tutta la campagna):", [
        ("256", "Preferito dal piano."), ("128", "Se 256 non entra in memoria.")])]
    root = RESULTS_ROOT / datetime.now().strftime("protocollo_%Y%m%d_%H%M%S")
    root.mkdir(parents=True)
    cfg = dict(smoke=smoke, device=device, batch=batch, creato=datetime.now().isoformat(timespec="seconds"))
    p = percorsi(root)
    p["config"].write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return p, cfg


def protocollo_completo():
    p, cfg = apri_protocollo()
    if p is None:
        return
    while True:
        passo = prossimo_passo(p, cfg)
        stampa_stato(p, cfg, passo)
        if passo == "fine":
            digest = (p["calibrazione"] / "final.sha256").read_text(
                encoding="utf-8"
            ).strip()
            if lancia("-m", "src.scripts.final_protocol", "check-final",
                      "--manifest", p["calibrazione"] / "final.json",
                      "--sha256", digest):
                fine_campagna(p)
            return
        if passo == "fine-smoke":
            print("\n  Prova smoke completata e verificata: la pipeline funziona. Ora puoi avviare il protocollo completo.")
            return
        if passo == "attesa-approvazione":
            istruzioni_approvazione(p)
            return
        if passo == "attesa-freeze":
            print("  Freeze incompleto: conservare gli artefatti e verificare il lock.")
            return
        if passo == "attesa-calibrazione":
            print(f"  Calibrazione non completata o incoerente: {p['calibrazione']}.")
            print("  Dopo revisione tecnica e arresto dei worker, usare la CLI")
            print("  calibrate con --retry-reason e --workers-stopped.")
            return
        scelta = scegli(f"Prossimo passo: {passo}", [
            ("Esegui solo questo passo", ""),
            ("Esegui tutti i passi fino al prossimo stop", "Una sola conferma per gli stage scientifici; stop per errori o approvazioni del gruppo."),
        ], zero="Torna al menu principale")
        if scelta == -1:
            return
        automatico = scelta == 1
        autorizzato = False
        while True:
            # Una conferma per gli stage scientifici rimanenti; i gate
            # WIS, freeze, valutazione ufficiale e retry restano invariati.
            if automatico and passo in STAGES[1:] and not autorizzato:
                if not si_no(f"  Avviare tutti gli stage scientifici da {passo} a M4? Puo' richiedere ore.", False):
                    return
                autorizzato = True
            if not esegui_passo(p, cfg, passo, automatico=automatico) or not automatico:
                break
            passo = prossimo_passo(p, cfg)
            if passo in ("fine", "fine-smoke", "attesa-approvazione", "attesa-freeze", "attesa-calibrazione"):
                break


# --------------------------------------------------------------------------- menu principale

def main():
    titolo("GreenEarthNet - avvio interattivo")
    print(f"  Dati: {DATA_DIR}")
    if not (DATA_DIR / "train_multi_output_clear_sky").is_dir():
        sys.exit("  Cartella train_multi_output_clear_sky non trovata. Metti i dati in DATA/ "
                 "oppure imposta la variabile GREENEARTHNET_DATA_DIR.")
    while True:
        scelta = scegli("Cosa vuoi fare?", [
            ("Esperimento libero", "Scegli i modelli. Training sul fit e risultati esplorativi sulla selection interna."),
            ("Protocollo completo", "Lancia run_campaign.py e final_protocol.py fino ai checkpoint dei 2 finalisti, "
                                    "poi chiede se fare i test con run_evaluation.py."),
        ], zero="Esci")
        if scelta == -1:
            return
        if scelta == 0:
            esperimento_libero()
        else:
            protocollo_completo()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrotto dall'utente.")
