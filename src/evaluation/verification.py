"""Ricalcoli per verificare tabelle e predizioni già esportate."""
from io import StringIO

import numpy as np
import pandas as pd

from src.evaluation.report_metrics import METRIC_EPS


def compare_csv(actual, expected, label):
    """Confronta schema, ordine e valori usando la precisione della serializzazione CSV."""
    expected = pd.read_csv(StringIO(expected.to_csv(index=False)))
    try:
        pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_exact=False,
                                      rtol=1e-10, atol=1e-12)
    except AssertionError as exc:
        raise ValueError(f"{label}: ricalcolo non coerente con la tabella.") from exc


def replay_area_bootstrap(reference, candidate, metric, *, reps, seed):
    """Replica le stime pooled e gli intervalli dal supporto già aggregato per area."""
    if metric not in ("mae", "wis") or type(reps) is not int or reps < 1:
        raise ValueError("Ricetta bootstrap incoerente.")
    field = "sum_abs" if metric == "mae" else "sum_wis"
    left = reference.set_index("area").sort_index()
    right = candidate.set_index("area").sort_index()
    if (not left.index.is_unique or not left.index.equals(right.index)
            or not left.n_valid.equals(right.n_valid)):
        raise ValueError("Supporti bootstrap non appaiati per area.")
    selected = left.n_valid > 0
    counts = left.loc[selected, "n_valid"].to_numpy(dtype=np.int64)
    refs = left.loc[selected, field].to_numpy(dtype=np.float64)
    models = right.loc[selected, field].to_numpy(dtype=np.float64)
    size = len(counts)
    if (not size or (left.n_valid < 0).any() or not np.isfinite(refs).all()
            or not np.isfinite(models).all() or (refs < 0).any() or (models < 0).any()):
        raise ValueError("Statistiche di area non valide.")
    delta = refs - models
    rows = {
        "metric": metric, "n_areas": size, "n_valid": int(counts.sum()),
        "areas_improved": int(np.count_nonzero(delta > 0)),
        "reference_score": refs.sum() / counts.sum(),
        "candidate_score": models.sum() / counts.sum(),
        "absolute_improvement": delta.sum() / counts.sum(),
        "relative_improvement_pct": 100 * delta.sum() / refs.sum() if refs.sum() > METRIC_EPS else np.nan,
        "bootstrap_seed": seed, "bootstrap_reps": reps, "valid_relative_reps": 0,
        "absolute_p025": np.nan, "absolute_p975": np.nan, "relative_p025": np.nan, "relative_p975": np.nan,
        "status": "insufficient_areas" if size == 1 else "fragile_few_areas" if size < 10 else "descriptive",
    }
    if size == 1:
        return rows
    samples = np.random.default_rng(seed).integers(size, size=(reps, size))
    gain = delta[samples].sum(axis=1)
    n = counts[samples].sum(axis=1)
    baseline = refs[samples].sum(axis=1)
    defined = baseline > METRIC_EPS
    rows["absolute_p025"], rows["absolute_p975"] = np.percentile(gain / n, (2.5, 97.5))
    rows["valid_relative_reps"] = int(defined.sum())
    if defined.all():
        rows["relative_p025"], rows["relative_p975"] = np.percentile(100 * gain / baseline, (2.5, 97.5))
    return rows
