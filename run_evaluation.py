
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


TEST_DATA_DIRS: list[Path] = []                       # es. [Path("D:/hidden_test")]
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints_finali"
OUTPUT_DIR = PROJECT_ROOT / "risultati_valutazione"

from src.config import QUANTILES  # noqa: E402
from src.evaluation import metrics as M  # noqa: E402

ENSEMBLE = "ensemble"
CAL = "_calibrated"
BATCH_SIZE = 128



def find_finalists(ckpt_dir: Path) -> list[Path]:
    """I due checkpoint non calibrati dei finalisti, in ordine alfabetico."""
    if not ckpt_dir.is_dir():
        raise SystemExit(f"Cartella checkpoint inesistente: {ckpt_dir}. "
                         "Copiare i due <famiglia>.pt dei finalisti in checkpoints_finali/ nella cartella del progetto.")
    found = sorted(p for p in ckpt_dir.glob("*.pt") if not p.stem.endswith("_calibrated"))
    if len(found) != 2:
        raise SystemExit(f"Attesi esattamente 2 checkpoint finalisti (non calibrati) in {ckpt_dir}, "
                         f"trovati {len(found)}: {[p.name for p in found]}")
    return found


def ensemble_weights(ckpt_dir: Path, members: list[str]) -> list[float]:
    """Pesi da ensemble_calibration.json se presente, altrimenti uniformi."""
    from src.modeling.ensemble import validate_weights
    path = ckpt_dir / "ensemble_calibration.json"
    if path.exists():
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("members") != members:
            raise SystemExit(f"Membri in {path.name} {record.get('members')} diversi dai checkpoint {members}.")
        return list(validate_weights(len(members), record["weights"]))
    return list(validate_weights(len(members)))


def _sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def calibration_factors(ckpt_dir: Path, paths: list[Path], finalists: list[str]) -> dict[str, list[float]]:
    """Fattori di calibrazione disponibili: <famiglia>_calibrated.pt e ensemble_calibration.json.

    Ogni file calibrato deve derivare esattamente dal checkpoint non calibrato presente
    (sha256 del genitore), altrimenti l'avvio si interrompe.
    """
    import torch
    shas = {p.stem: _sha256(p) for p in paths}
    out = {}
    for p in paths:
        cal = ckpt_dir / f"{p.stem}{CAL}.pt"
        if not cal.exists():
            continue
        record = torch.load(cal, map_location="cpu", weights_only=True).get("calibration") or {}
        if record.get("parent_sha256") != shas[p.stem]:
            raise SystemExit(f"{cal.name} non deriva da {p.name} (sha256 del genitore diverso).")
        out[p.stem + CAL] = list(record["factors"])
    path = ckpt_dir / "ensemble_calibration.json"
    if path.exists():
        record = json.loads(path.read_text(encoding="utf-8"))
        if "factors" in record:
            members = record.get("member_sha256", {})
            if members and any(members.get(m) != shas.get(m) for m in finalists):
                raise SystemExit(f"{path.name} riferisce checkpoint diversi da quelli in {ckpt_dir}.")
            out[ENSEMBLE + CAL] = list(record["factors"])
    return out


def load_models(paths: list[Path], device):
    """Carica i finalisti e verifica che condividano lo stesso scaler."""
    from src.modeling.training import load_checkpoint
    models, scaler = {}, None
    for p in paths:
        model, sc, ck = load_checkpoint(p, device)
        if scaler is None:
            scaler = sc
        elif sc.to_dict() != scaler.to_dict():
            raise SystemExit(f"Il checkpoint {p.name} usa uno scaler diverso dagli altri.")
        name = ck["name"]
        if name in models:
            raise SystemExit(f"Due checkpoint della stessa famiglia: {name}.")
        models[name] = model
        print(f"  caricato {p.name}: famiglia {name}, ablation {ck['args'].get('ablation', 'none')}")
    return models, scaler



def load_references(data_dir: Path) -> dict[str, dict]:
    """Target (NaN dove mascherati) e persistenza per ogni file NPZ, come nel docstring di metrics.py."""
    refs = {}
    for npz in sorted(data_dir.rglob("*.npz")):
        meta = npz.with_suffix(".json")
        if not meta.exists():
            raise SystemExit(f"Manca il file JSON associato a {npz}.")
        feature_names = json.loads(meta.read_text(encoding="utf-8"))["feature_names"]
        with np.load(npz, allow_pickle=True) as d:
            for key in ("history", "history_mask", "target", "target_mask"):
                if key not in d.files:
                    raise SystemExit(f"{npz.name}: campo '{key}' mancante, impossibile calcolare le metriche.")
            target = np.asarray(d["target"], dtype=np.float32).copy()
            target[np.asarray(d["target_mask"], dtype=bool)] = np.nan
            naive = M.last_observation(d["history"], d["history_mask"], feature_names)
        if target.ndim != 3 or target.shape[1:] != (3, 3):
            raise SystemExit(f"{npz.name}: target con shape {target.shape}, attesa (N, 3, 3).")
        rel = npz.relative_to(data_dir).as_posix()
        refs[rel] = dict(target=target, naive=naive)
    if not refs:
        raise SystemExit(f"Nessun file NPZ trovato in {data_dir}.")
    return refs


def align(sample_ids, refs: dict[str, dict], prefix: str):
    """Riordina target e persistenza secondo gli ID delle predizioni (prefix/<file>:<indice>)."""
    targets, naives = [], []
    for sid in sample_ids:
        sid = str(sid)
        if not sid.startswith(prefix + "/"):
            raise SystemExit(f"ID inatteso: {sid}")
        rel, idx = sid[len(prefix) + 1:].rsplit(":", 1)
        targets.append(refs[rel]["target"][int(idx)])
        naives.append(refs[rel]["naive"][int(idx)])
    n_total = sum(len(r["target"]) for r in refs.values())
    if len(sample_ids) != n_total:
        raise SystemExit(f"Predette {len(sample_ids)} finestre su {n_total} presenti nel test.")
    return np.stack(targets), np.stack(naives)


def predict(model, dataset, scaler, device) -> tuple[np.ndarray, np.ndarray]:
    """Quantili in scala originale (N, 3 step, 3 VI, 3 quantili) e relativi ID."""
    from src.evaluation.evaluator import evaluate_model
    from src.preprocessing.contracts import make_loader
    out = evaluate_model(model, make_loader(dataset, BATCH_SIZE), scaler=scaler, device=device,
                         inference_only=True)["predictions"]
    return np.asarray(out["y_pred"]), np.asarray(out["sample_ids"])



def metric_rows(name: str, split: str, pred: np.ndarray, target: np.ndarray, naive: np.ndarray) -> list[dict]:
    rows = []
    for k, vi in enumerate(M.VIS):
        m = M.metrics(pred[:, :, k, :], target[:, :, k], naive[:, k], quantiles=list(QUANTILES))
        rows.append(dict(model=name, split=split, vi=vi, **m))
    return rows


def model_options(finalists: list[str], calibrated: list[str]) -> list[str]:
    """Finalisti ed ensemble, ciascuno seguito dalla versione calibrata se disponibile."""
    options = []
    for name in [*finalists, ENSEMBLE]:
        options.append(name)
        if name + CAL in calibrated:
            options.append(name + CAL)
    return options


def ask_choice(options: list[str]) -> list[str]:
    print("\nQuale modello valutare?")
    for i, name in enumerate(options, 1):
        base = name.removesuffix(CAL)
        label = "ensemble dei due finalisti" if base == ENSEMBLE else "finalista"
        if name.endswith(CAL):
            label += ", intervalli calibrati"
        print(f"  {i}. {name}  ({label})")
    print(f"  {len(options) + 1}. tutti")
    while True:
        choice = input("Scelta: ").strip().lower()
        if choice in ("tutti", str(len(options) + 1)):
            return options
        if choice.isdigit() and 1 <= int(choice) <= len(options):
            return [options[int(choice) - 1]]
        if choice in options:
            return [choice]
        print("Scelta non valida, riprova.")


def resolve_choice(arg: str | None, options: list[str]) -> list[str]:
    if arg is None:
        return ask_choice(options)
    if arg == "tutti":
        return options
    numbers = [str(i) for i in range(1, len(options) + 1)]
    if arg in numbers:
        return [options[int(arg) - 1]]
    if arg in options:
        return [arg]
    raise SystemExit(f"--model non valido: {arg}. Ammessi: {options + numbers + ['tutti']}")



def valid_data_dir(path: Path, verbose: bool = False) -> bool:
    """True se la cartella esiste e contiene almeno un file .npz."""
    path = Path(path).expanduser()
    ok = path.is_dir() and any(path.rglob("*.npz"))
    if not ok and verbose:
        print(f"Dataset non trovato o senza file .npz: {path}")
    return ok


def ask_data_dir() -> Path:
    """Chiede da tastiera il percorso del dataset finche' non e' valido."""
    while True:
        raw = input("\nPer favore inserire qui il percorso (path) del dataset che vuoi utilizzare: ")
        path = Path(raw.strip().strip('"').strip("'")).expanduser()
        if raw.strip() and valid_data_dir(path):
            return path
        print("Percorso non valido: la cartella deve esistere e contenere i file <area>.npz e <area>.json.")


def main(argv=None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", nargs="+", type=Path, default=list(TEST_DATA_DIRS),
                        help="Una o piu' cartelle di test (<area>.npz + <area>.json).")
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--model", default=None,
                        help="Nome famiglia, 'ensemble', con suffisso '_calibrated' per la versione "
                             "calibrata, numero del menu o 'tutti'. Se omesso viene chiesto.")
    parser.add_argument("--device", default="auto")
    a = parser.parse_args(argv)
    a.data_dir = [d for d in a.data_dir if valid_data_dir(d, verbose=True)] or [ask_data_dir()]

    from src.core.runtime import select_device
    import torch
    from src.modeling.calibration import scale_intervals
    from src.modeling.ensemble import combine_raw_predictions
    from src.preprocessing.dataset import GreenEarthNetDataset

    device = select_device(a.device)
    print(f"Checkpoint da {a.checkpoint_dir.resolve()} (device {device})")
    paths = find_finalists(a.checkpoint_dir.resolve())
    models, scaler = load_models(paths, device)
    finalists = sorted(models)
    if [p.stem for p in paths] != finalists:
        raise SystemExit(f"I nomi dei file {[p.name for p in paths]} devono essere <famiglia>.pt ({finalists}).")
    factors = calibration_factors(a.checkpoint_dir.resolve(), paths, finalists)
    print("  calibrazioni disponibili: " + (", ".join(factors) or "nessuna"))
    selected = resolve_choice(a.model, model_options(finalists, list(factors)))
    bases = {name.removesuffix(CAL) for name in selected}
    needed = finalists if ENSEMBLE in bases else sorted(bases)
    weights = ensemble_weights(a.checkpoint_dir.resolve(), finalists) if ENSEMBLE in bases else None

    out = a.out.resolve() / datetime.now().strftime("valutazione_%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for data_dir in a.data_dir:
        data_dir = data_dir.expanduser().resolve()
        split = data_dir.name
        print(f"\nTest: {data_dir}")
        refs = load_references(data_dir)
        dataset = GreenEarthNetDataset("custom", data_dir=data_dir, scaler=scaler,
                                       climate_dropout_prob=0, weather_dropout_prob=0,
                                       trusted_custom_npz=True)
        preds, ids = {}, None
        for name in needed:
            print(f"  predizione {name} ...")
            preds[name], model_ids = predict(models[name], dataset, scaler, device)
            if ids is not None and not np.array_equal(ids, model_ids):
                raise SystemExit("I finalisti hanno restituito finestre in ordine diverso.")
            ids = model_ids
        if ENSEMBLE in bases:
            preds[ENSEMBLE] = combine_raw_predictions([preds[m] for m in finalists], weights)
        for name in selected:
            if name.endswith(CAL):
                raw = torch.as_tensor(preds[name.removesuffix(CAL)])
                preds[name] = scale_intervals(raw, factors[name]).numpy()
        target, naive = align(ids, refs, prefix=data_dir.name)
        for name in selected:
            rows.extend(metric_rows(name, split, preds[name], target, naive))
            np.savez_compressed(out / f"{name}_{split}_predictions.npz",
                                sample_ids=ids, y_pred=preds[name], y_true=target, naive=naive)

    table = pd.DataFrame(rows)
    table.to_csv(out / "metrics.csv", index=False)
    (out / "run_info.json").write_text(json.dumps(dict(
        checkpoints=[p.name for p in paths], finalists=finalists, evaluated=selected,
        ensemble_weights=weights, calibration_factors={n: factors[n] for n in selected if n in factors},
        test_dirs=[str(d) for d in a.data_dir],
        quantiles=list(QUANTILES)), indent=2), encoding="utf-8")

    cols = [c for c in ("model", "split", "vi", "n_items", "rmse", "mae", "mase", "crps", "pinball_loss",
                        "coverage", "interval_width") if c in table.columns]
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print("\n" + table[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nMetriche salvate in {out / 'metrics.csv'}")
    return out


if __name__ == "__main__":
    main()
