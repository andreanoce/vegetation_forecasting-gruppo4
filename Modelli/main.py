"""
Pipeline: dati -> training -> calibrazione degli intervalli -> valutazione -> metriche.

Si lancia dalla cartella principale del progetto:
  python -m Modelli.main                                  # cnn_grud, training + val interna
  python -m Modelli.main --model tft --eval-official      # alla fine anche id / ood-s / ood-t
  python -m Modelli.main --eval-official --baselines --plots   # + baseline e grafici
  python -m Modelli.main --eval-only --eval-official      # valuta il checkpoint, niente training
  python -m Modelli.main --holdout-areas 0.1 --eval-official   # + validazione spaziale (10% aree)
  python -m Modelli.main --epochs 1 --limit 2000          # prova veloce
  python -m Modelli.main --model cnn_grud --help          # iperparametri del modello

Valutazione: tutta con src/Eval (evaluate_model, baseline, report, grafici). I risultati vanno
in --out-dir: un .json + .csv per modello e split, piu' comparison.csv (overall) e
comparison_macro.csv (media sui 3 indici).

Calibrazione (--calib): dopo il training si stima un fattore k per indice che allarga
(o stringe) gli intervalli [q0.1, q0.9] attorno alla mediana fino a coverage 0.80 su:
  val    la validazione temporale interna
  space  la validazione spaziale (aree tenute fuori, serve --holdout-areas): imita ood-s,
         quindi stima meglio quanto allargare sui dati nuovi
  auto   (default) space se c'e', altrimenti val;  none = nessuna calibrazione
k finisce nel checkpoint (chiave "interval_scale") e --eval-only lo riusa. Le metriche si
salvano sia originali sia "(calibrato)". id / ood-s / ood-t non si usano mai per stimarlo.

Ogni modello sta in un file con il suo nome (modello + training) e va registrato
in MODELS. Il file deve esporre: NAME, CKPT, build_parser(ap), build_model(),
fit(args, data, device).
"""

from __future__ import annotations

import argparse
import importlib
import json
import time
from pathlib import Path

import torch

from preprocess import build_datasets, make_loader
from src.Eval import (CalibratedModel, DeterministicPersistenceBaseline,
                      ProbabilisticPersistenceBaseline, build_comparison_table,
                      evaluate_with_loss, fit_interval_scale, generate_all_report_plots,
                      load_trained, plot_model_comparison, print_metrics_summary,
                      save_evaluation_results)

MODELS = {
    "cnn_grud": "Modelli.cnn_grud",       # nome da riga di comando -> modulo
    "tft": "Modelli.tft",
}
# nome nei report (lo stesso usato da src/Eval) -> chiave in data
OFFICIAL_SPLITS = [("val_id", "id"), ("ood_s", "ood_s"), ("ood_t", "ood_t")]
OUT_DIR = Path(__file__).resolve().parent / "results"
CALIB_SETS = {"val": "val", "space": "val_space"}     # --calib -> chiave in data


def get_device() -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.version.hip:
        # ROCm su Windows (GPU AMD): MIOpen non riesce a compilare i suoi kernel a runtime
        # (manca <type_traits> per hiprtc) -> si usano i kernel nativi di PyTorch.
        torch.backends.cudnn.enabled = False
    return device


def load_model_module(name: str):
    if name not in MODELS:
        raise SystemExit(f"Modello sconosciuto '{name}'. Disponibili: {', '.join(MODELS)}")
    return importlib.import_module(MODELS[name])


def calibration_set(data: dict, which: str):
    """Ritorna (nome, dataset) su cui stimare k, o (None, None) con --calib none."""
    if which == "none":
        return None, None
    if which == "auto":
        which = "space" if "val_space" in data else "val"
    if CALIB_SETS[which] not in data:
        raise SystemExit("--calib space richiede --holdout-areas > 0")
    return which, data[CALIB_SETS[which]]


def calibrate(module, model, data: dict, which: str, device):
    """Ritorna (k, nome del set) con cui la coverage su quel set e' 0.80, o (None, None)."""
    name, ds = calibration_set(data, which)
    if ds is None:
        return None, None
    report = evaluate_with_loss(model, make_loader(ds, 1024), device, data["scaler"], module.NAME,
                                name, keep_predictions=True)
    return fit_interval_scale(report["predictions"]).tolist(), name


def models_to_evaluate(module, model, data: dict, k, baselines: bool) -> dict:
    """nome -> modello. Tutti rispettano il contratto di evaluate_model."""
    models = {module.NAME: model}
    if k is not None:
        models[f"{module.NAME} (calibrato)"] = CalibratedModel(model, data["scaler"], k)
    if baselines:
        models["persistence"] = DeterministicPersistenceBaseline()
        models["persistence_prob"] = ProbabilisticPersistenceBaseline().fit(
            make_loader(data["train"], 1024))
    return models


def evaluate_and_save(models: dict, splits: dict, device, scaler, out_dir: Path,
                      plots: bool = False) -> list[dict]:
    """Valuta ogni modello su ogni split con src/Eval; salva report, tabelle e grafici."""
    reports = []
    for split, ds in splits.items():
        for name, model in models.items():
            report = evaluate_with_loss(model, make_loader(ds, 1024), device, scaler, name, split,
                                        keep_predictions=plots)
            save_evaluation_results(report, out_dir)
            if plots:
                generate_all_report_plots(report, out_dir / "plots")
                del report["predictions"]
            reports.append(report)
    table = build_comparison_table(reports, save_csv_path=out_dir / "comparison.csv")
    build_comparison_table(reports, section="macro_overall",
                           save_csv_path=out_dir / "comparison_macro.csv")
    if plots:
        for metric in ("rmse", "crps"):
            plot_model_comparison(table, metric=metric,
                                  save_path=out_dir / "plots" / f"comparison_{metric}.png")
    return reports


def parse_args():
    # 1° passaggio: solo --model, per sapere quali iperparametri aggiungere
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--model", default="cnn_grud", choices=list(MODELS))
    name = pre.parse_known_args()[0].model
    module = load_model_module(name)

    # 2° passaggio: opzioni della pipeline + iperparametri del modello scelto
    ap = argparse.ArgumentParser(description=__doc__, parents=[pre],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-official", action="store_true",
                    help="valuta anche sugli split ufficiali id / ood-s / ood-t")
    ap.add_argument("--holdout-areas", type=float, default=0.0,
                    help="frazione di aree del train tenute fuori come validazione spaziale "
                         "(es. 0.1); 0 = nessuna")
    ap.add_argument("--calib", default="auto", choices=["auto", "val", "space", "none"],
                    help="su quale validazione calibrare gli intervalli")
    ap.add_argument("--eval-only", action="store_true",
                    help="niente training: valuta il checkpoint --ckpt (con la sua calibrazione)")
    ap.add_argument("--baselines", action="store_true",
                    help="valuta anche le due baseline di persistenza di src/Eval")
    ap.add_argument("--plots", action="store_true", help="salva i grafici di src/Eval")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="default: Modelli/results/<modello>")
    module.build_parser(ap)
    return ap.parse_args(), module


def main():
    args, module = parse_args()
    device = get_device()
    print(f"Modello: {module.NAME}  device: {device}")

    # 1. Dati
    t0 = time.time()
    data = build_datasets(include_official_splits=args.eval_official,
                          holdout_areas=args.holdout_areas)
    info = data["split_info"]
    print(f"Dati pronti in {time.time() - t0:.0f}s: train {info['n_train']} "
          f"(fino al {info['train_period'][1]}), val {info['n_val']} "
          f"(dal {info['val_period'][0]})")
    if "val_space" in data:
        print(f"Validazione spaziale: {info['n_val_space']} finestre da "
              f"{len(info['holdout_areas'])} aree tenute fuori ({', '.join(info['holdout_areas'])})")

    # 2. Training (early stopping sulla validazione temporale interna) o checkpoint esistente
    scaler = data["scaler"]
    if args.eval_only:
        model, ck = load_trained(module, args.ckpt, data["train"].feature_names, scaler, device)
        k, calib_name = ck.get("interval_scale"), ck.get("calibrated_on")
        print(f"Checkpoint: {args.ckpt} (epoca {ck.get('epoch', '?')}, "
              f"calibrazione: {calib_name or 'nessuna'})")
    else:
        model, va, best_ep = module.fit(args, data, device)
        print(f"\nMiglior modello (epoca {best_ep}, val loss {va['loss']:.4f}) salvato in {args.ckpt}")

        # 3. Calibrazione degli intervalli, salvata nel checkpoint
        k, calib_name = calibrate(module, model, data, args.calib, device)
        if k is not None:
            ck = torch.load(args.ckpt, map_location="cpu")
            ck.update(interval_scale=k, calibrated_on=calib_name)
            torch.save(ck, args.ckpt)
            print(f"Calibrazione su '{calib_name}': k = {[round(v, 3) for v in k]} (NDVI, GNDVI, EVI)")

    # 4. Valutazione in scala originale, con src/Eval
    splits = {"val_interna": data["val"]}
    if "val_space" in data:
        splits["val_spaziale"] = data["val_space"]
    if args.eval_official:
        splits.update({name: data[key] for name, key in OFFICIAL_SPLITS})
    out_dir = args.out_dir or OUT_DIR / module.NAME
    models = models_to_evaluate(module, model, data, k, args.baselines)
    reports = evaluate_and_save(models, splits, device, scaler, out_dir, args.plots)

    # a schermo: con --eval-official solo gli split ufficiali, del modello calibrato se c'e' k;
    # su disco finiscono comunque tutti i modelli e tutti gli split
    shown_model = module.NAME if k is None else f"{module.NAME} (calibrato)"
    official = {name for name, _ in OFFICIAL_SPLITS}
    for report in reports:
        meta = report["metadata"]
        if meta["model_name"] == shown_model and (not args.eval_official or meta["split"] in official):
            print_metrics_summary(report, show_climate=True)
    print(build_comparison_table(reports).round(4).to_string(index=False))

    # 5. Informazioni sul run
    (out_dir / "run_info.json").write_text(json.dumps(
        dict(args={key: str(v) for key, v in vars(args).items()}, split_info=info,
             calibration=dict(on=calib_name, interval_scale=k)), indent=2))
    print(f"\nRisultati salvati in {out_dir}")


if __name__ == "__main__":
    main()
