"""Confronta le statistiche ufficiali con quelle stimate sulle finestre di fit."""

import argparse

import numpy as np

from src.config import FEATURE_NAMES, TARGET_NAMES
from src.preprocessing.scaler import ArcsinhScaler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--save", default=None, help="Salva lo scaler fit-only in un nuovo JSON fuori da DATA")
    args = ap.parse_args()
    official = ArcsinhScaler()
    fit = ArcsinhScaler.fit_on_train()
    print("Finestre di fit:", fit.provenance["fit_windows"])
    print("SHA256 ID fit:", fit.provenance["fit_id_sha256"])
    for kind, names in (("feature", FEATURE_NAMES), ("target", TARGET_NAMES)):
        mean_o, var_o, std_o = (getattr(official, f"{kind}_{k}") for k in ("mean", "var", "std"))
        mean_f, var_f, std_f = (getattr(fit, f"{kind}_{k}") for k in ("mean", "var", "std"))
        diff = (mean_f - mean_o) / std_o
        print(f"\n{kind}: max |delta media| / std ufficiale = {np.max(np.abs(diff)):.6f}")
        print(f"{ 'Variabile':40} {'Media off':>12} {'Media fit':>12} {'Var off':>12} {'Var fit':>12} {'Shift/std':>10}")
        for n, mo, mf, vo, vf, d in zip(names, mean_o, mean_f, var_o, var_f, diff, strict=True):
            print(f"{n:40} {mo:12.6f} {mf:12.6f} {vo:12.6f} {vf:12.6f} {d:10.4f}")
        print(f"Rapporto std fit/official: [{min(std_f/std_o):.6f}, {max(std_f/std_o):.6f}]")
    restored = ArcsinhScaler.from_dict(fit.to_dict())
    assert restored.to_dict() == fit.to_dict()
    probe = np.array([[.2, .4, .1], [.7, .6, .5]], np.float32)
    np.testing.assert_allclose(fit.inverse_transform_target(fit.transform_target(probe)), probe, atol=1e-6)
    print("Serializzazione e round-trip target: OK")
    if args.save:
        print("Salvato:", fit.to_json(args.save))


if __name__ == "__main__":
    main()
