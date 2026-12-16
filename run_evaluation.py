"""Valutazione finale dell'ensemble consegnato.

Usa solo l'ensemble a 2 finalisti (cnn_grud, gru_compact) in `checkpoints_finali/ensemble/`,
l'endpoint designato dal freeze. Gli altri ensemble presenti (es. ensemblefull/) vengono ignorati.
Si valutano `ensemble` (media dei quantili raw con i pesi del JSON) ed `ensemble_calibrated`
(intervalli scalati con i fattori del JSON).

Dataset di test, scelto all'avvio da un menu:
    [1] Hidden test     chiede il percorso della cartella (<area>.npz + <area>.json con target
                        e target_mask); se trova gia' una cartella hidden la propone come default
    [2] Test ufficiali  val_id, ood_s e ood_t della cartella DATA
Da riga di comando: --test hidden | ufficiale | <percorso>.

Output in risultati_valutazione/valutazione_<data_ora>/: metrics.csv, predizioni NPZ per
endpoint e split, run_info.json.
Se il test non contiene 'target'/'target_mask' il runner salva solo le predizioni (NPZ con
sample_ids e y_pred) e stampa un riepilogo, senza calcolare metriche.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import QUANTILES  # noqa: E402
from src.evaluation import metrics as M  # noqa: E402

HIDDEN_TEST_DIR: Path | None = None      # es. Path("/content/hidden_test"); altrimenti ricerca automatica
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints_finali"
OUTPUT_DIR = PROJECT_ROOT / "risultati_valutazione"
CALIBRATION_JSON = "ensemble_calibration.json"
CAL = "_calibrated"
ENSEMBLE_NAME = "ensemble"   # unico ensemble valutato (2 finalisti del freeze)
BATCH_SIZE = 128
OFFICIAL_SPLITS = ("val_id", "ood_s", "ood_t")



def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_ensembles(ckpt_dir: Path) -> list[dict]:
    """Trova l'ensemble ENSEMBLE_NAME in ckpt_dir o nelle sottocartelle e ne verifica i membri."""
    from src.modeling.ensemble import validate_weights
    if not ckpt_dir.is_dir():
        raise SystemExit(f"Cartella checkpoint inesistente: {ckpt_dir}.")
    folders = [d for d in (ckpt_dir, *sorted(ckpt_dir.iterdir())) if (d / CALIBRATION_JSON).is_file()
               and json.loads((d / CALIBRATION_JSON).read_text(encoding="utf-8")).get("name", "ensemble") == ENSEMBLE_NAME]
    if not folders:
        raise SystemExit(f"Ensemble '{ENSEMBLE_NAME}' non trovato in {ckpt_dir} o nelle sue sottocartelle.")
    ensembles = []
    for folder in folders:
        record = json.loads((folder / CALIBRATION_JSON).read_text(encoding="utf-8"))
        name = str(record.get("name", "ensemble"))
        members = sorted(p.stem for p in folder.glob("*.pt") if not p.stem.endswith(CAL))
        if record.get("members") != members:
            raise SystemExit(f"{folder.name}: membri nel JSON {record.get('members')} diversi dai .pt {members}.")
        paths = {m: folder / f"{m}.pt" for m in members}
        shas = {m: sha256(p) for m, p in paths.items()}
        if record.get("member_sha256", shas) != shas:
            raise SystemExit(f"{folder.name}: i .pt non sono quelli calibrati nel JSON (sha256 diverso).")
        factors = [float(k) for k in record["factors"]]
        if len(factors) != 3:
            raise SystemExit(f"{folder.name}: attesi 3 fattori di calibrazione, trovati {len(factors)}.")
        ensembles.append(dict(name=name, folder=folder, members=members, paths=paths, sha256=shas,
                              weights=list(validate_weights(len(members), record["weights"])),
                              factors=factors))
    names = [e["name"] for e in ensembles]
    if len(set(names)) != len(names):
        raise SystemExit(f"Nomi di ensemble ripetuti: {names}. Tenere una sola cartella per ensemble.")
    return ensembles


def load_members(ensembles: list[dict], device):
    """Un modello per sha256 distinto; tutti devono condividere lo stesso scaler."""
    from src.modeling.training import load_checkpoint
    models, scaler = {}, None
    for e in ensembles:
        for m in e["members"]:
            sha = e["sha256"][m]
            if sha in models:
                continue
            model, sc, ck = load_checkpoint(e["paths"][m], device)
            if ck["name"] != m:
                raise SystemExit(f"{e['paths'][m]}: contiene la famiglia {ck['name']}, non {m}.")
            if ck.get("calibration") is not None:
                raise SystemExit(f"{e['paths'][m]}: i membri devono essere non calibrati.")
            if scaler is None:
                scaler = sc
            elif sc.to_dict() != scaler.to_dict():
                raise SystemExit(f"{e['paths'][m]} usa uno scaler diverso dagli altri checkpoint.")
            models[sha] = (m, model)
            print(f"  caricato {e['folder'].name}/{m}.pt (ablation {ck['args'].get('ablation', 'none')})")
    return models, scaler



def valid_data_dir(path: Path) -> bool:
    path = Path(path).expanduser()
    return path.is_dir() and any(path.rglob("*.npz"))


def find_hidden_test() -> Path | None:
    from src.config import DATA_DIR
    candidates = [HIDDEN_TEST_DIR, os.getenv("GREENEARTHNET_HIDDEN_TEST_DIR")]
    for root in (DATA_DIR, PROJECT_ROOT, PROJECT_ROOT.parent):
        if root.is_dir():
            candidates += sorted(p for p in root.iterdir() if p.is_dir() and p.name.lower().startswith("hidden"))
    for c in candidates:
        if c and valid_data_dir(Path(c)):
            return Path(c).expanduser().resolve()
    return None


def ask_path(default: Path | None = None) -> Path:
    """Chiede il percorso del dataset di test; con Invio usa il default, se c'e'."""
    hint = f" [Invio = {default}]" if default else ""
    while True:
        raw = input(f"Inserisci il path del dataset di test{hint}: ").strip().strip('"').strip("'")
        if not raw and default:
            return default
        if raw and valid_data_dir(Path(raw)):
            return Path(raw).expanduser().resolve()
        print("  Percorso non valido: la cartella deve esistere e contenere i file <area>.npz e <area>.json.")


def official_tests() -> list[tuple[str, Path]]:
    from src import config
    dirs = dict(zip(OFFICIAL_SPLITS, (config.VAL_ID_DIR, config.OOD_S_DIR, config.OOD_T_DIR)))
    missing = [str(d) for d in dirs.values() if not valid_data_dir(d)]
    if missing:
        raise SystemExit("Test ufficiali non trovati: " + ", ".join(missing) +
                         ". Impostare GREENEARTHNET_DATA_DIR sulla cartella DATA.")
    print("  Test ufficiali: " + ", ".join(f"{s} ({d})" for s, d in dirs.items()))
    return list(dirs.items())


def hidden_or_ask() -> list[tuple[str, Path]]:
    found = find_hidden_test()
    if found is None:
        print("  Hidden test non trovato (HIDDEN_TEST_DIR, GREENEARTHNET_HIDDEN_TEST_DIR o cartella hidden*).")
        found = ask_path()
    else:
        print(f"  OK, l'hidden test e' gia' stato trovato: {found}")
    return [(found.name, found)]


def choose_tests(arg: str | None) -> list[tuple[str, Path]]:
    """Lista di (nome split, cartella). Lo split 'custom' usa il nome della cartella."""
    if arg is not None:
        key = arg.strip().lower()
        if key in ("hidden", "hidden test"):
            return hidden_or_ask()
        if key in ("ufficiale", "test ufficiale", "official"):
            return official_tests()
        path = Path(arg).expanduser()
        if not valid_data_dir(path):
            raise SystemExit(f"--test non valido: {arg} (atteso hidden, ufficiale o una cartella con NPZ).")
        return [(path.resolve().name, path.resolve())]
    print("\nSu quale dataset vuoi fare il test?")
    print("  [1] Hidden test ")
    print("  [2] Test ufficiali    (val_id, ood_s, ood_t gia' presenti in DATA)")
    while True:
        answer = input("Scelta [1/2]: ").strip()
        if answer == "1":
            path = ask_path(default=find_hidden_test())
            return [(path.name, path)]
        if answer == "2":
            return official_tests()
        print("  Scelta non valida: scrivi 1 oppure 2.")


def load_references(data_dir: Path) -> tuple[dict[str, dict], bool]:
    """Target (NaN dove mascherati) e persistenza per ogni NPZ, come nel docstring di metrics.py.

    Restituisce anche se il test ha le etichette. Se tutti gli NPZ sono privi di `target` e
    `target_mask` il runner salva solo le predizioni (nessuna metrica); un test misto e' un errore.
    """
    refs, labelled = {}, set()
    for npz in sorted(data_dir.rglob("*.npz")):
        meta = npz.with_suffix(".json")
        if not meta.exists():
            raise SystemExit(f"Manca il file JSON associato a {npz}.")
        feature_names = json.loads(meta.read_text(encoding="utf-8"))["feature_names"]
        with np.load(npz, allow_pickle=True) as d:
            for key in ("history", "history_mask"):
                if key not in d.files:
                    raise SystemExit(f"{npz.name}: campo '{key}' mancante, impossibile fare inferenza.")
            has_target = "target" in d.files and "target_mask" in d.files
            if not has_target and ("target" in d.files or "target_mask" in d.files):
                raise SystemExit(f"{npz.name}: presente solo uno tra 'target' e 'target_mask'.")
            naive = M.last_observation(d["history"], d["history_mask"], feature_names)
            target = None
            if has_target:
                target = np.asarray(d["target"], dtype=np.float32).copy()
                target[np.asarray(d["target_mask"], dtype=bool)] = np.nan
        if target is not None and (target.ndim != 3 or target.shape[1:] != (3, 3)):
            raise SystemExit(f"{npz.name}: target con shape {target.shape}, attesa (N, 3, 3).")
        labelled.add(has_target)
        refs[npz.relative_to(data_dir).as_posix()] = dict(target=target, naive=naive, n=len(naive))
    if not refs:
        raise SystemExit(f"Nessun file NPZ trovato in {data_dir}.")
    if len(labelled) > 1:
        raise SystemExit(f"{data_dir}: alcuni NPZ hanno 'target' e altri no; usare un test omogeneo.")
    return refs, labelled.pop()


def align(sample_ids, refs: dict[str, dict], prefix: str):
    """Riordina target e persistenza secondo gli ID delle predizioni (prefix/<file>:<indice>).

    Il target e' None se il test non ha etichette.
    """
    targets, naives = [], []
    for sid in sample_ids:
        sid = str(sid)
        if not sid.startswith(prefix + "/"):
            raise SystemExit(f"ID inatteso: {sid}")
        rel, idx = sid[len(prefix) + 1:].rsplit(":", 1)
        if refs[rel]["target"] is not None:
            targets.append(refs[rel]["target"][int(idx)])
        naives.append(refs[rel]["naive"][int(idx)])
    n_total = sum(r["n"] for r in refs.values())
    if len(sample_ids) != n_total:
        raise SystemExit(f"Predette {len(sample_ids)} finestre su {n_total} presenti nel test.")
    return (np.stack(targets) if targets else None), np.stack(naives)


def make_dataset(split: str, folder: Path, scaler):
    from src.preprocessing.dataset import GreenEarthNetDataset
    from src.config import resolve_dataset_folder
    common = dict(scaler=scaler, climate_dropout_prob=0, weather_dropout_prob=0)
    # Una cartella esterna può chiamarsi come uno split ufficiale.
    # Verificare anche il percorso prima di usare i dati interni configurati.
    if split in OFFICIAL_SPLITS and folder.resolve() == resolve_dataset_folder(split).resolve():
        return GreenEarthNetDataset(split, allow_official_evaluation=True, **common)
    try:
        return GreenEarthNetDataset("custom", data_dir=folder, trusted_custom_npz=True, **common)
    except ValueError as exc:
        if "split ufficiale" in str(exc).lower():
            raise SystemExit(f"{folder} e' uno split ufficiale: rilanciare e scegliere [2] Test ufficiali.")
        raise



def predict(model, dataset, scaler, device, batch) -> tuple[np.ndarray, np.ndarray]:
    """Quantili in scala originale (N, 3 step, 3 VI, 3 quantili) e relativi ID."""
    from src.evaluation.evaluator import evaluate_model
    from src.preprocessing.contracts import make_loader
    out = evaluate_model(model, make_loader(dataset, batch), scaler=scaler, device=device,
                         inference_only=True)["predictions"]
    return np.asarray(out["y_pred"]), np.asarray(out["sample_ids"])


def metric_rows(name: str, split: str, pred: np.ndarray, target: np.ndarray, naive: np.ndarray) -> list[dict]:
    rows = []
    for k, vi in enumerate(M.VIS):
        m = M.metrics(pred[:, :, k, :], target[:, :, k], naive[:, k], quantiles=list(QUANTILES))
        rows.append(dict(model=name, split=split, vi=vi, **m))
    return rows


def main(argv=None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test", default=None,
                        help="'hidden', 'ufficiale' o percorso di una cartella di test. Se omesso viene chiesto.")
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--model", nargs="+", default=None,
                        help="Endpoint da valutare: ensemble, ensemble_calibrated. Default: entrambi.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch", type=int, default=BATCH_SIZE)
    a = parser.parse_args(argv)

    import torch
    from src.core.runtime import select_device
    from src.modeling.calibration import scale_intervals
    from src.modeling.ensemble import combine_raw_predictions

    device = select_device(a.device)
    ckpt_dir = a.checkpoint_dir.resolve()
    print(f"Checkpoint da {ckpt_dir} (device {device})")
    ensembles = find_ensembles(ckpt_dir)
    for e in ensembles:
        print(f"  {e['name']}: {len(e['members'])} membri ({', '.join(e['members'])}), "
              f"pesi {[round(w, 4) for w in e['weights']]}, fattori {[round(k, 4) for k in e['factors']]}")
    endpoints = [n for e in ensembles for n in (e["name"], e["name"] + CAL)]
    selected = endpoints if a.model is None else a.model
    unknown = [n for n in selected if n not in endpoints]
    if unknown:
        raise SystemExit(f"--model non valido: {unknown}. Ammessi: {endpoints}")
    active = [e for e in ensembles if {e["name"], e["name"] + CAL} & set(selected)]

    tests = choose_tests(a.test)
    models, scaler = load_members(active, device)

    out = a.out.resolve() / datetime.now().strftime("valutazione_%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=False)
    rows, unlabelled = [], {}
    for split, folder in tests:
        print(f"\nTest {split}: {folder}")
        refs, labelled = load_references(folder)
        if not labelled:
            print("  ATTENZIONE: il test non contiene 'target'/'target_mask': "
                  "salvo solo le predizioni, nessuna metrica.")
        dataset = make_dataset(split, folder, scaler)
        raw, ids = {}, None
        needed = {e["sha256"][m] for e in active for m in e["members"]}
        for sha in sorted(needed, key=lambda s: models[s][0]):
            family, model = models[sha]
            print(f"  predizione {family} ...")
            raw[sha], model_ids = predict(model, dataset, scaler, device, a.batch)
            if ids is not None and not np.array_equal(ids, model_ids):
                raise SystemExit("I membri hanno restituito finestre in ordine diverso.")
            ids = model_ids
        target, naive = align(ids, refs, prefix=folder.name)
        for e in active:
            ens = combine_raw_predictions([raw[e["sha256"][m]] for m in e["members"]], e["weights"])
            preds = {e["name"]: ens,
                     e["name"] + CAL: scale_intervals(torch.as_tensor(ens), e["factors"]).numpy()}
            for name, pred in preds.items():
                if name not in selected:
                    continue
                if labelled:
                    rows.extend(metric_rows(name, split, pred, target, naive))
                    np.savez_compressed(out / f"{name}_{split}_predictions.npz",
                                        sample_ids=ids, y_pred=pred, y_true=target, naive=naive)
                else:
                    np.savez_compressed(out / f"{name}_{split}_predictions.npz",
                                        sample_ids=ids, y_pred=pred, naive=naive)
                    unlabelled.setdefault(split, []).append(name)

    table = pd.DataFrame(rows)
    if rows:
        table.to_csv(out / "metrics.csv", index=False)
    (out / "run_info.json").write_text(json.dumps(dict(
        checkpoint_dir=str(ckpt_dir), evaluated=selected,
        ensembles={e["name"]: dict(folder=e["folder"].name, members=e["members"], weights=e["weights"],
                                   factors=e["factors"], member_sha256=e["sha256"]) for e in active},
        tests={s: str(d) for s, d in tests}, unlabelled_tests=sorted(unlabelled),
        quantiles=list(QUANTILES)), indent=2), encoding="utf-8")

    if unlabelled:
        print("\nRiepilogo test senza etichette (solo predizioni):")
        for split, names in unlabelled.items():
            for name in names:
                print(f"  {split:<24} {name:<22} -> {out / f'{name}_{split}_predictions.npz'}")
        print("  NPZ: sample_ids (<cartella>/<area>.npz:<finestra>), y_pred (N, 3 step, 3 VI, "
              f"3 quantili {list(QUANTILES)}), naive (persistenza).")
    if not rows:
        print(f"\nNessuna metrica calcolata (test senza target). Risultati in {out}")
        return out

    cols = [c for c in ("model", "split", "vi", "n_items", "rmse", "mae", "mase", "crps", "pinball_loss",
                        "coverage", "interval_width") if c in table.columns]
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print("\n" + table[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        num = [c for c in ("mae", "crps", "coverage", "interval_width") if c in table.columns]
        print("\nMedia sui tre indici:")
        print(table.groupby(["split", "model"], sort=False)[num].mean().to_string(float_format=lambda v: f"{v:.4f}"))
    print(f"\nMetriche salvate in {out / 'metrics.csv'}")
    return out


if __name__ == "__main__":
    main()
