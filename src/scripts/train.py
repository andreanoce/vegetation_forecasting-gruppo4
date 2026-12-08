"""Entry point provvisorio A.5.1a; il preprocessing resta in src/preprocessing.

Training e debug solo sulle partizioni interne (fit / train_val). Estensioni: reservation
della meta' calibration della validation e fine-tuning climatico a budget fisso.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.config import CALIBRATION_FRACTION_OF_VAL
from src.core.runtime import get_device, select_device, set_seed
from src.evaluation.service import evaluate_and_save
from src.modeling.checkpoints import checkpoint_info
from src.modeling.integrated import execute, safe_run_dir, selected_dataset
from src.modeling.registry import AVAILABLE_MODELS, MODEL_MODULES as MODELS, load_model_module
from src.protocol.inputs import INTERNAL

OFFICIAL = ("val_id", "ood_s", "ood_t")


def parse_args():
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre.add_argument("--model", choices=AVAILABLE_MODELS, default="cnn_grud")
    module = load_model_module(pre.parse_known_args()[0].model)
    ap = argparse.ArgumentParser(description=__doc__, parents=[pre], allow_abbrev=False)
    module.build_parser(ap)
    ap.set_defaults(ckpt=None)
    from src.modeling.ablations import ABLATIONS, validate_ablation
    ap.add_argument("--ablation", choices=ABLATIONS, default="none")
    ap.add_argument("--fixed-budget", action="store_true", help="LR costante, tutte le epoche, best checkpoint conservato.")
    ap.add_argument("--mode", choices=("train", "eval", "predict"), required=True)
    ap.add_argument("--split", choices=(*INTERNAL, *OFFICIAL, "custom"))
    ap.add_argument("--data-dir", type=Path, help="Solo per predict custom.")
    ap.add_argument("--trusted-npz", action="store_true",
                    help="Abilita pickle per NPZ custom di provenienza verificata.")
    ap.add_argument("--run-dir", type=Path, required=True, help="Nuova directory risultati (fuori da DATA).")
    ap.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    ap.add_argument("--val-batch", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--scaler-path", type=Path, help="Scaler fit-only gia' verificato; solo training.")
    ap.add_argument("--val-reduction", choices=("pooled", "equal"), default="equal",
                    help="Riduzione della loss di validation (con una sola validation interna coincidono).")
    ap.add_argument("--fixed-manifest", action="store_true", help="Manifest congelato dello split, obbligatorio per training completo.")
    ap.add_argument("--calibration-fraction", type=float,
                    help=f"Compatibilità CLI: {CALIBRATION_FRACTION_OF_VAL} per il debug senza manifest, "
                         "0 con manifest fisso. La calibration è sempre riservata.")
    ap.add_argument("--run-scope", choices=("exploratory", "campaign"), default="exploratory",
                    help="La campagna imposta questo scope nelle ricette gestite dal suo runner.")
    ap.add_argument("--baselines", action="store_true", help="Stima baseline solo sul fit durante training.")
    ap.add_argument("--plots", action="store_true")
    ap.add_argument("--official-final", action="store_true", help="Evaluation ufficiale esplicita, solo dopo freeze.")
    args = ap.parse_args()
    try:
        validate_ablation(args.model, args.ablation)
    except ValueError as exc:
        ap.error(str(exc))
    if args.mode != "train" and (args.ablation != "none" or args.fixed_budget):
        ap.error("Ablation e fixed-budget solo in train; eval/predict usano la ricetta del checkpoint.")
    if args.fixed_manifest and (args.mode != "train" or args.val_reduction != "equal"):
        ap.error("fixed-manifest solo in train con val-reduction equal.")
    if args.run_scope == "campaign" and not args.fixed_manifest:
        ap.error("Lo scope campagna richiede il manifest fisso.")
    fraction = CALIBRATION_FRACTION_OF_VAL if args.mode == "train" and not args.fixed_manifest else 0.
    if args.calibration_fraction is not None and args.calibration_fraction != fraction:
        ap.error(f"calibration-fraction deve essere {fraction} per la modalità scelta.")
    args.calibration_fraction = fraction
    if min(args.batch, args.val_batch, args.epochs, args.patience) <= 0 or args.limit < 0 or args.num_workers < 0:
        ap.error("Batch, epochs, patience positivi; limit e workers non negativi.")
    if args.trusted_npz and not (args.mode == "predict" and args.split == "custom"):
        ap.error("--trusted-npz è ammesso solo per predict custom.")
    if args.mode == "train":
        if args.split or args.data_dir or args.ckpt or args.official_final:
            ap.error("Training esclusivamente sul fit/validation comune; non specificare split, data-dir, ckpt o official-final.")
    else:
        if args.ckpt is None or args.split is None or args.scaler_path or args.baselines:
            ap.error("Eval/predict richiedono ckpt e split; scaler dal checkpoint; niente fit/baselines.")
        if (args.split == "custom") != (args.data_dir is not None):
            ap.error("--data-dir richiesto solo per split custom.")
        if args.split in OFFICIAL and (args.mode != "eval" or not args.official_final or args.limit):
            ap.error("Gli split ufficiali richiedono --mode eval --official-final dopo il freeze.")
        if args.official_final and args.split not in OFFICIAL:
            ap.error("--official-final solo per gli split ufficiali.")
        if args.mode == "predict" and args.plots:
            ap.error("Predict senza metriche supervisionate; esporta le predizioni.")
    return args


def main():
    execute(parse_args())


if __name__ == "__main__":
    main()
