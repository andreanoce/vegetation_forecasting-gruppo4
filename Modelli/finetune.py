"""
Fine-tuning per classe climatica di Koppen.

Si parte dal modello generale (allenato su tutto il train, checkpoints/cnn_grud_best.pt)
e lo si continua ad allenare, con learning rate piu' basso, solo sulle finestre di train
di una classe climatica. Early stopping sulla validazione interna della STESSA classe.
id / ood-s / ood-t servono solo per la valutazione, mai per allenare.

  python finetune.py --climate Cfb                    # generale vs fine-tuned
  python finetune.py --climate Cfb --baselines        # + i due confronti di controllo
  python finetune.py --climate Dfb --freeze-encoder   # allena solo decoder + teste
  python finetune.py --climate Cfb --epochs 1 --limit 2000   # prova veloce

Varianti confrontate:
  generale         il checkpoint di partenza, senza altro training
  fine-tuned       generale + training sulla sola classe
  generale+epoche  (--baselines) generale + le STESSE epoche e lo stesso lr, ma su tutto il
                   train: separa l'effetto della specializzazione da quello di allenare di piu'
  da zero          (--baselines) modello nuovo allenato solo sulla classe, con la ricetta
                   originale: mostra cosa porta il pre-training su tutto il train
Tutte le varianti scelgono l'epoca migliore sulla validazione interna della classe.

Valutazione: val, id e ood-t divisi in [classe] / [altre classi] (per vedere se il modello
dimentica il resto). In ood-s il clima e' sempre "unknown", quindi si valuta per intero.
Risultati in checkpoints/finetune/<classe>.metrics.json, checkpoint nella stessa cartella
(valutabili anche con evaluate.py --ckpt ...).
"""

from __future__ import annotations

import argparse
import collections
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset

from Modelli import cnn_grud as module
from main import get_device
from metrics import format_table, save_json
from preprocess import build_datasets, make_loader

OUT_DIR = Path(__file__).resolve().parent / "checkpoints" / "finetune"


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--climate", default="Cfb", help="classe di Koppen su cui specializzare")
    ap.add_argument("--base-ckpt", type=Path, default=module.CKPT, help="modello generale")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4, help="~10 volte piu' basso del training")
    ap.add_argument("--lr-patience", type=int, default=1)
    ap.add_argument("--lr-factor", type=float, default=0.5)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=module.SEED)
    ap.add_argument("--limit", type=int, default=0, help="usa solo N finestre di train (debug)")
    ap.add_argument("--freeze-encoder", action="store_true",
                    help="congela CNN + encoder GRU-D, allena solo decoder e teste")
    ap.add_argument("--baselines", action="store_true",
                    help="allena anche 'generale+epoche' e 'da zero'")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    return ap.parse_args()


def by_climate(ds, climate: str, same: bool = True) -> Subset:
    """Finestre di `ds` della classe `climate` (same=True) o di tutte le altre."""
    keep = (ds.climate == climate) if same else (ds.climate != climate)
    return Subset(ds, np.flatnonzero(keep).tolist())


def load_base(path: Path, data: dict, device):
    ck = torch.load(path, map_location=device)
    model = module.build_model(data["train"].feature_names, data["scaler"], ck["args"]).to(device)
    model.load_state_dict(ck["model"])     # compresa la media degli indici per GRU-D
    return model, ck["args"]


def train_variant(name, model, train_set, val_set, base_hp, overrides, args, data, device):
    """Allena `model` con fit() di cnn_grud: stessi loop, early stopping e salvataggio."""
    hp = dict(base_hp, **overrides, seed=args.seed, limit=args.limit,
              ckpt=args.out_dir / f"{module.NAME}_{args.climate}_{name.replace(' ', '_')}.pt",
              finetune_variant=name, climate=args.climate)
    run_args = argparse.Namespace(**hp)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n### {name}: {len(train_set)} finestre di train, {n_train:,} parametri allenabili")
    t = time.time()
    model, va, best_ep = module.fit(run_args, dict(data, train=train_set, val=val_set),
                                    device, model=model)
    print(f"{name}: epoca migliore {best_ep}, val loss {va['loss']:.4f}, "
          f"{time.time() - t:.0f}s -> {run_args.ckpt}")
    return model


def main():
    args = parse_args()
    device = get_device()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    data = build_datasets(include_official_splits=True)
    print(f"Dati pronti in {time.time() - t0:.0f}s")

    counts = collections.Counter(data["train"].climate)
    if args.climate not in counts:
        avail = ", ".join(f"{c} ({n})" for c, n in counts.most_common())
        raise SystemExit(f"Classe '{args.climate}' non presente nel train. Disponibili: {avail}")

    c = args.climate
    tr_c, va_c = by_climate(data["train"], c), by_climate(data["val"], c)
    print(f"Classe {c}: train {len(tr_c)} / {len(data['train'])}, "
          f"val {len(va_c)} / {len(data['val'])} finestre")
    if len(va_c) == 0:
        raise SystemExit(f"Nessuna finestra di validazione per {c}: niente early stopping possibile")

    eval_sets = {
        f"val [{c}]": va_c,
        f"id [{c}]": by_climate(data["id"], c), "id [altre]": by_climate(data["id"], c, False),
        f"ood-t [{c}]": by_climate(data["ood_t"], c),
        "ood-t [altre]": by_climate(data["ood_t"], c, False),
        "ood-s [tutto]": data["ood_s"],      # clima sempre "unknown" in ood-s
    }
    ft = dict(epochs=args.epochs, patience=args.patience, lr=args.lr, wd=args.wd,
              lr_patience=args.lr_patience, lr_factor=args.lr_factor, batch=args.batch)

    # --- varianti -------------------------------------------------------------
    models = {}
    models["generale"], base_hp = load_base(args.base_ckpt, data, device)

    model, _ = load_base(args.base_ckpt, data, device)
    if args.freeze_encoder:
        for part in (model.cnn, model.encoder):
            part.requires_grad_(False)
    models["fine-tuned"] = train_variant("fine-tuned", model, tr_c, va_c, base_hp,
                                         dict(ft, freeze_encoder=args.freeze_encoder),
                                         args, data, device)

    if args.baselines:
        model, _ = load_base(args.base_ckpt, data, device)
        models["generale+epoche"] = train_variant("generale+epoche", model, data["train"], va_c,
                                                  base_hp, ft, args, data, device)

        # ricetta originale (lr, epoche, patience del checkpoint generale), solo sulla classe
        model = module.build_model(data["train"].feature_names, data["scaler"], base_hp).to(device)
        model.set_vi_mean(module.observed_vi_mean(data["train"]).to(device))
        models["da zero"] = train_variant("da zero", model, tr_c, va_c, base_hp,
                                          dict(batch=args.batch), args, data, device)

    # --- valutazione ------------------------------------------------------------
    results = {}
    for name, model in models.items():
        results[name] = {}
        for split, ds in eval_sets.items():
            if len(ds) == 0:
                continue
            results[name][split] = module.evaluate(model, make_loader(ds, 1024), device,
                                                   data["scaler"])

    for metric in ("RMSE", "CRPS", "coverage"):
        print(f"\n{metric} medio sui 3 indici (coverage ideale 0.80)")
        splits = [s for s in eval_sets if s in results["generale"]]
        print(f"{'':16s}" + "".join(f"{s:>16s}" for s in splits))
        for name, res in results.items():
            print(f"{name:16s}" + "".join(f"{res[s]['mean'][metric]:16.4f}" for s in splits))
        print(f"{'(finestre)':16s}" + "".join(f"{len(eval_sets[s]):16d}" for s in splits))

    print("\n" + format_table(results["fine-tuned"][f"id [{c}]"], f"== fine-tuned, id [{c}] =="))

    out = args.out_dir / f"{c}.metrics.json"
    save_json(dict(climate=c, settings={k: str(v) for k, v in vars(args).items()},
                   n_windows={s: len(d) for s, d in eval_sets.items()}, results=results), out)
    print(f"\nMetriche salvate in {out}")


if __name__ == "__main__":
    main()
