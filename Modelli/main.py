"""
Pipeline: dati -> training -> calibrazione degli intervalli -> valutazione -> metriche.

  python main.py                                  # cnn_grud, training + val interna
  python main.py --model cnn_grud --eval-official # alla fine anche id / ood-s / ood-t
  python main.py --holdout-areas 0.1 --eval-official   # + validazione spaziale (10% aree)
  python main.py --epochs 1 --limit 2000          # prova veloce
  python main.py --model cnn_grud --help          # iperparametri del modello

Calibrazione (--calib): dopo il training si stima un fattore k per indice che allarga
(o stringe) gli intervalli [q0.1, q0.9] attorno alla mediana fino a coverage 0.80 su:
  val    la validazione temporale interna
  space  la validazione spaziale (aree tenute fuori, serve --holdout-areas): imita ood-s,
         quindi stima meglio quanto allargare sui dati nuovi
  auto   (default) space se c'e', altrimenti val;  none = nessuna calibrazione
k finisce nel checkpoint (chiave "interval_scale") e evaluate.py lo usa. Le metriche si
stampano sia originali sia "(calibrato)". id / ood-s / ood-t non si usano mai per stimarlo.

Ogni modello sta in un file con il suo nome (modello + training) e va registrato
in MODELS. Il file deve esporre: NAME, CKPT, build_parser(ap), build_model(),
fit(args, data, device), evaluate(model, loader, device, scaler), run_epoch().
"""

from __future__ import annotations

import argparse
import importlib
import time

import torch

from metrics import (fit_interval_scale, format_table, metrics_from_model, quantiles_to_raw,
                     save_json)
from preprocess import build_datasets, make_loader

MODELS = {
    "cnn_grud": "cnn_grud",       # nome da riga di comando -> file .py
    "tft": "tft",
}
OFFICIAL_SPLITS = [("id", "id"), ("ood-s", "ood_s"), ("ood-t", "ood_t")]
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


def fit_calibration(module, model, ds, device, scaler):
    """Fattori k (uno per indice) che portano la coverage a 0.80 su `ds`."""
    r = module.run_epoch(model, make_loader(ds, 1024), device)
    return fit_interval_scale(quantiles_to_raw(r["q"], scaler), r["y"].numpy(),
                              r["valid"].numpy() > 0)


def evaluate_splits(module, model, splits: dict, device, scaler, interval_scale=None) -> dict:
    """Metriche in scala originale per ogni split; con interval_scale anche "(calibrato)"."""
    results = {}
    for name, ds in splits.items():
        r = module.run_epoch(model, make_loader(ds, 1024), device)
        args = (r["q"], r["y"], r["valid"], r["persist"], scaler)
        results[name] = dict(metrics_from_model(*args), loss=r["loss"])
        if interval_scale is not None:
            results[f"{name} (calibrato)"] = metrics_from_model(*args, interval_scale=interval_scale)
    return results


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

    # 2. Training (early stopping sulla validazione temporale interna)
    model, va, best_ep = module.fit(args, data, device)
    print(f"\nMiglior modello (epoca {best_ep}, val loss {va['loss']:.4f}) salvato in {args.ckpt}")

    # 3. Calibrazione degli intervalli, salvata nel checkpoint
    calib_name, calib_ds = calibration_set(data, args.calib)
    k = None
    if calib_ds is not None:
        k = fit_calibration(module, model, calib_ds, device, data["scaler"])
        ck = torch.load(args.ckpt, map_location="cpu")
        ck.update(interval_scale=k.tolist(), calibrated_on=calib_name)
        torch.save(ck, args.ckpt)
        print(f"Calibrazione su '{calib_name}': k = {k.round(3).tolist()} (NDVI, GNDVI, EVI)")

    # 4. Valutazione in scala originale
    splits = {"val_interna": data["val"]}
    if "val_space" in data:
        splits["val_spaziale"] = data["val_space"]
    if args.eval_official:
        splits.update({name: data[key] for name, key in OFFICIAL_SPLITS})
    results = evaluate_splits(module, model, splits, device, data["scaler"], k)
    # a schermo: con --eval-official solo id / ood-s / ood-t (calibrati, se c'e' k);
    # nel .metrics.json finiscono comunque tutti gli split, originali e calibrati
    if args.eval_official:
        shown = [name if k is None else f"{name} (calibrato)" for name, _ in OFFICIAL_SPLITS]
    else:
        shown = list(results)
    print("Metriche in scala originale\n")
    for name in shown:
        print(format_table(results[name], f"== {name} ==") + "\n")

    # 5. Salvataggio
    metrics_path = args.ckpt.with_suffix(".metrics.json")
    save_json(dict(results, calibration=dict(on=calib_name, interval_scale=None if k is None
                                             else k.tolist()), split_info=info), metrics_path)
    print(f"Metriche salvate in {metrics_path}")


if __name__ == "__main__":
    main()
