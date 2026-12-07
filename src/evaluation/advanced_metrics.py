"""P.5.4: metriche raw su popolazioni appaiate e bootstrap per area."""
from __future__ import annotations

import numpy as np
from src.evaluation.report_metrics import compute_metrics_slice, METRIC_EPS

from src.core.validation import require
from src.evaluation.report_schema import WINDOW_COUNT_FIELDS, count_windows

INDEX = ('NDVI', 'GNDVI', 'EVI')
BOUNDS = np.array([5, 10, 15, 20, 25, 30])
LEAD_LABELS = ('01-05', '06-10', '11-15', '16-20', '21-25', '26-30', '31+')
Q = np.array([.1, .5, .9])
BOOT_SEED = 2026
BOOT_REPS = 2000
PROB_KEYS = frozenset((
    'above_q90',
    'below_q10',
    'calibration_error',
    'coverage',
    'crossing_rate',
    'crps',
    'crps_std',
    'empirical_coverage_q10',
    'empirical_coverage_q50',
    'empirical_coverage_q90',
    'interval_width',
    'mpiw',
    'picp',
    'pinball_loss',
    'pinball_loss_std',
    'pinball_q0.10',
    'pinball_q0.10_std',
    'pinball_q0.50',
    'pinball_q0.50_std',
    'pinball_q0.90',
    'pinball_q0.90_std',
    'pinball_q10',
    'pinball_q50',
    'pinball_q90',
    'quantile_calibration_error',
    'quantile_crossing_rate',
    'wis',
))

def lead_bins(days):
    days = np.asarray(days)
    require(np.issubdtype(days.dtype, np.integer) and (days > 0).all(), 'Lead interi positivi richiesti.')
    return np.searchsorted(BOUNDS, days, side='left')

def checked_population(y, pred, valid, last, areas, climate, days, kind):
    y, pred, last = (
        np.asarray(v, dtype=np.float64)
        for v in (y, pred, last)
    )
    valid, areas, climate, days = map(
        np.asarray, (valid, areas, climate, days)
    )

    require(
        kind in ('point_only', 'probabilistic'),
        'Tipo di forecast non valido.'
    )

    n = len(y)
    allowed_q = (1, 3) if kind == 'point_only' else (3,)

    require(
        n > 0
        and y.shape == valid.shape == (n, 3, 3)
        and pred.ndim == 4
        and pred.shape[:3] == y.shape
        and pred.shape[-1] in allowed_q
        and last.shape == (n, 3)
        and areas.shape == climate.shape == (n,)
        and days.shape == (n, 3),
        'Shape non conformi.'
    )

    require(
        ((valid == 0) | (valid == 1)).all() and valid.any(),
        'Maschera non valida.'
    )

    valid = valid.astype(bool)

    require(
        np.isfinite(y[valid]).all()
        and not np.isinf(last).any(),
        'Target valido o anchor non finito.'
    )

    require(
        np.isfinite(pred).all()
        and (np.diff(pred, axis=-1) >= 0).all(),
        'Quantili non finiti o crossing.'
    )

    # Compatibilita' con il formato point-only storico.
    # I tre slot identici non rappresentano una distribuzione.
    if kind == 'point_only' and pred.shape[-1] == 3:
        require(
            np.array_equal(pred[..., 0], pred[..., 1])
            and np.array_equal(pred[..., 1], pred[..., 2]),
            'Output point-only non degenere.'
        )
        pred = pred[..., 1:2]

    bins = lead_bins(days)

    require(
        (np.diff(days, axis=1) > 0).all(),
        'Lead non crescenti.'
    )

    require(
        all(str(v).strip() for v in areas)
        and all(str(v).strip() for v in climate),
        'Metadati mancanti.'
    )

    # Supporto canonico E.3.2, in unita' VI raw.
    # Per WIS la soglia resta candidata fino alla ratifica.
    valid = valid & np.isfinite(y) & (np.abs(y) <= 1.0)

    return (
        y,
        pred,
        valid,
        np.broadcast_to(last[:, None, :], y.shape),
        areas,
        climate,
        bins,
    )

def slice_metrics(y, pred, valid, last, select, kind, *, include_window_counts=False):
    """Metriche canoniche e diagnostiche sul medesimo supporto raw."""

    m = valid & select
    n = int(m.sum())

    if kind == 'point_only':
        result = compute_metrics_slice(
            y,
            pred,
            m,
            last_clear_bcast=last,
            quantiles=(0.5,),
        )
        median = pred[..., 0]

    else:
        result = compute_metrics_slice(
            y,
            pred,
            m,
            last_clear_bcast=last,
        )
        median = pred[..., 1]

    result.update(
        bias_y_minus_pred=(
            float((y[m] - median[m]).mean())
            if n else np.nan
        ),
        n_windows=result["n_windows_evaluated"],
    )
    if include_window_counts:
        result["n_windows_population"] = count_windows(np.broadcast_to(select, y.shape))
    else:
        for field in WINDOW_COUNT_FIELDS:
            del result[field]

    if kind == 'point_only':
        # NaN mantiene lo schema tabellare senza attribuire
        # significato probabilistico alla previsione puntuale.
        result.update({key: np.nan for key in PROB_KEYS})

    else:
        result.update(
            below_q10=(
                float((y[m] < pred[..., 0][m]).mean())
                if n else np.nan
            ),
            above_q90=(
                float((y[m] > pred[..., 2][m]).mean())
                if n else np.nan
            ),
        )

    return result


def macro_average(rows, expected_groups):
    """Media equa delle metriche definite dei gruppi; supporto distinto per metrica."""
    count_keys = {
        'n_items',
        'n_valid',
        'n_mase_valid',
        'n_windows',
        *WINDOW_COUNT_FIELDS,
    }
    out = {'n_groups': len(rows), 'n_groups_expected': expected_groups,
           'n_groups_nonempty': sum(row['n_valid'] > 0 for row in rows)}
    for key in rows[0]:
        if key in count_keys:
            if key not in ('n_windows', *WINDOW_COUNT_FIELDS):  # Le finestre possono sovrapporsi.
                out[key] = int(sum(row[key] for row in rows))
        else:
            values = [float(row[key]) for row in rows if np.isfinite(row[key])]
            out[key] = float(np.mean(values)) if values else np.nan
            out[f'{key}_n_groups'] = len(values)
    return out


def summarize(y, pred, valid, last, areas, climate, days, kind, *, include_window_counts=False):
    """Una riga per aggregazione; gruppi fisici e indici non mescolati in un macro."""
    y, pred, valid, last, areas, climate, bins = checked_population(y, pred, valid, last, areas, climate, days, kind)
    n = len(y)
    shape = y.shape
    rows, area_stats = [], []
    all_mask = np.ones(shape, dtype=bool)
    step = np.arange(3)[None, :, None]
    index = np.arange(3)[None, None, :]

    def add(level, group, mask, sub_group=''):
        mask = np.broadcast_to(mask, shape)
        result = slice_metrics(y, pred, valid, last, mask, kind, include_window_counts=include_window_counts)
        rows.append(dict(level=level, group=str(group), sub_group=str(sub_group), **result))
        return result

    overall = add('overall', 'all', all_mask)
    index_rows = [add('by_target', name, index == j) for j, name in enumerate(INDEX)]
    for s in range(3):
        add('by_step', f'step_{s+1}', step == s)
        for j, name in enumerate(INDEX):
            add('by_step_and_target', f'step_{s+1}', (step == s) & (index == j), name)
    for code, label in enumerate(LEAD_LABELS):
        mask = (bins == code)[..., None]
        add('by_lead', label, mask)
        for j, name in enumerate(INDEX):
            add('by_lead_and_target', label, mask & (index == j), name)
    for cl in sorted(set(climate.tolist())):
        add('by_climate', cl, (climate == cl)[:, None, None])
    arows = []
    for a in sorted(set(areas.tolist())):
        m = (areas == a)[:, None, None]
        r = add('by_area', a, m)
        arows.append(r)
        # Statistiche sufficienti sullo stesso supporto
        # delle metriche canoniche E.3.2.
        sel = valid & m

        yt, pp = y[sel], pred[sel]
        err = yt[:, None] - pp

        median_idx = 0 if kind == 'point_only' else 1

        area_stats.append({
            'area': str(a),
            'n_valid': int(sel.sum()),
            'n_windows': r['n_windows'],
            'sum_abs': float(
                np.abs(err[:, median_idx]).sum()
            ),
            'sum_wis': (
                float(
                    (2 / 3)
                    * np.maximum(Q * err, (Q - 1) * err).sum()
                )
                if kind == 'probabilistic'
                else np.nan
            ),
        })
        if include_window_counts:
            area_stats[-1].update({key: r[key] for key in WINDOW_COUNT_FIELDS})
    for level, group_rows in (('macro_index', index_rows), ('macro_area', arows)):
        macro = macro_average(group_rows, len(group_rows))
        macro['n_windows'] = overall['n_windows']
        if include_window_counts:
            macro.update({key: overall[key] for key in WINDOW_COUNT_FIELDS})
        rows.append(dict(level=level, group='all', sub_group='', **macro))
    return rows, area_stats


def paired_area_bootstrap(reference, candidate, metric, *, reps=BOOT_REPS, seed=BOOT_SEED):
    """Intervalli percentili descrittivi condizionati alle predizioni, non ai retraining.

    Ogni replica campiona le stesse aree (con rimpiazzo) nei due modelli e
    ricalcola la metrica pooled, pesando i target validi. Positivo = miglioramento.
    """
    require(metric in ('mae', 'wis') and reps >= 1, 'Metrica o repliche non valide.')
    a = sorted(reference, key=lambda x: x['area']); b = sorted(candidate, key=lambda x: x['area'])
    require([r['area'] for r in a] == [r['area'] for r in b] and len({r['area'] for r in a}) == len(a)
            and [r['n_valid'] for r in a] == [r['n_valid'] for r in b], 'Aree o supporto non appaiati.')
    n = np.asarray([r['n_valid'] for r in a], dtype=int)
    key = 'sum_abs' if metric == 'mae' else 'sum_wis'
    x, y = (np.asarray([r[key] for r in rows], dtype=float) for rows in (a, b))
    require((n >= 0).all() and np.isfinite(x).all() and np.isfinite(y).all()
            and (x >= 0).all() and (y >= 0).all(), 'Statistiche bootstrap non valide.')
    keep = n > 0
    n, x, y = n[keep], x[keep], y[keep]
    require(len(n) > 0, 'Nessuna area con target validi.')
    total = n.sum(); diff = x-y; k = len(n)
    abs_gain = float(diff.sum()/total)
    pct_gain = float(100*diff.sum()/x.sum()) if x.sum() > METRIC_EPS else np.nan
    result = dict(metric=metric, n_areas=k, n_valid=int(total), areas_improved=int((diff > 0).sum()),
                  reference_score=float(x.sum()/total), candidate_score=float(y.sum()/total),
                  absolute_improvement=abs_gain, relative_improvement_pct=pct_gain,
                  bootstrap_seed=seed, bootstrap_reps=reps, valid_relative_reps=0,
                  absolute_p025=np.nan, absolute_p975=np.nan, relative_p025=np.nan, relative_p975=np.nan,
                  status='insufficient_areas' if k < 2 else ('fragile_few_areas' if k < 10 else 'descriptive'))
    if k < 2:
        return result
    draws = np.random.default_rng(seed).integers(0, k, size=(reps, k))
    num = diff[draws].sum(axis=1); den = x[draws].sum(axis=1)
    boot_abs = num/n[draws].sum(axis=1)
    result['absolute_p025'], result['absolute_p975'] = map(float, np.quantile(boot_abs, [.025, .975]))
    good = den > METRIC_EPS
    result['valid_relative_reps'] = int(good.sum())
    # Non condizionare silenziosamente l'intervallo ai denominatori non nulli.
    if good.all():
        result['relative_p025'], result['relative_p975'] = map(float, np.quantile(100*num/den, [.025, .975]))
    return result
