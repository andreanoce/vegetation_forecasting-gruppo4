"""Verifica indipendente delle predizioni e delle metriche negli artefatti."""
import hashlib

from src.core.validation import require
from src.evaluation.report_schema import WINDOW_COUNT_FIELDS, WINDOW_COUNTS_SCHEMA, count_windows


def _independent_metrics(y, p, mask, last, kind):
    """Ricalcolo delle metriche dalle predizioni salvate.

    Le chiavi ufficiali vengono dallo script dei docenti (metrics.py), chiamato direttamente;
    le diagnostiche interne sono ricalcolate qui con formule indipendenti dal nucleo.
    """
    import warnings
    import numpy as np
    from src.evaluation import official
    y = np.asarray(y, dtype=np.float64)
    point = kind == 'point_only'
    q_list = [.5] if point else [.1, .5, .9]
    target = np.where(mask.astype(bool), y, np.nan)
    with np.errstate(all='ignore'), warnings.catch_warnings():  # slice vuote: lo script restituisce NaN
        warnings.simplefilter('ignore', RuntimeWarning)
        out = official.metrics(np.asarray(p, dtype=np.float64).reshape(-1, 1, p.shape[-1]),
                               target.reshape(-1, 1), np.asarray(last, dtype=np.float64).reshape(-1), q_list)
    out['n_windows'] = len(y)

    m = mask.astype(bool) & np.isfinite(y) & (np.abs(y) <= 1.0)
    yt, yp = y[m], p[m]
    nan = float('nan')

    def mean(v):
        return float(np.mean(v)) if len(v) else nan

    ae = np.abs(yp[:, 0 if point else 1] - yt)
    anchor = last[m]
    has_anchor = np.isfinite(anchor)
    den = float(np.abs(yt[has_anchor] - anchor[has_anchor]).sum())
    out.update(n_valid=len(yt), n_mase_valid=int(has_anchor.sum()),
               relmae_persistence=float(ae[has_anchor].sum())/den if den > 1e-12 else nan)
    if point:
        return out

    q = np.array(q_list)
    err = yt[:, None] - yp
    rho = np.maximum(q*err, (q-1)*err)
    coverage = mean((yt >= yp[:, 0]) & (yt <= yp[:, 2]))
    width = mean(yp[:, 2]-yp[:, 0])
    emp = np.array([mean(yt <= yp[:, j]) for j in range(3)])
    out.update(wis=mean((2/3)*rho.sum(axis=1)), picp=coverage, mpiw=width,
               quantile_crossing_rate=mean((np.diff(yp, axis=-1)<0).any(axis=-1)),
               calibration_error=abs(coverage-.8), quantile_calibration_error=float(np.mean(np.abs(emp-q))))
    for j, v in enumerate(q):
        out[f'pinball_q{int(round(v*100)):02d}'] = mean(rho[:, j])
        out[f'empirical_coverage_q{int(round(v*100)):02d}'] = float(emp[j])
    return out


def _check_metric_values(observed, expected, label):
    import numpy as np
    require(set(expected) <= set(observed), f'Metriche mancanti: {label}')
    for key, v in expected.items():
        raw = observed[key]
        try:
            actual = float('nan') if raw is None else float(raw)
        except (TypeError, ValueError):
            raise ValueError(f'Metrica non numerica: {label}/{key}') from None
        if key.startswith('n_'):
            ok = actual == v
        else:
            ok = np.isclose(actual, float(v), rtol=1e-6, atol=1e-8, equal_nan=True)
        require(ok, f'Metrica incoerente: {label}/{key}')


def check_prediction(path, expected, report, *, allow_legacy=True):
    """Verifica indipendente degli artefatti, con supporto storico in sola lettura.

    Il formato legacy non e' un report E.3.2 e non puo' alimentare ranking nuovi.
    """
    import numpy as np
    meta, overall = report.get('metadata', {}), report['overall']
    schema = meta.get('metric_schema')
    counts_schema = report.get('window_counts_schema')
    require(counts_schema in (None, WINDOW_COUNTS_SCHEMA), 'Schema dei conteggi delle finestre sconosciuto.')
    legacy = schema is None and 'crps_quantile_approx' in overall and 'wis' not in overall
    if legacy:
        require(allow_legacy, 'Report legacy non ammesso nella campagna E.3.2.')
    else:
        from src.evaluation.report_schema import METRIC_SCHEMA, CONVENTIONS, POINT_ONLY_NAMES
        require(schema == METRIC_SCHEMA and meta.get('metric_conventions') == CONVENTIONS,
                'Schema/convenzioni delle metriche non conformi.')
        require('crps_quantile_approx' not in overall, 'Alias storico in report E.3.2.')
        kind = meta.get('forecast_kind')
        require(kind in ('point_only','probabilistic'), 'Tipo di forecast non valido.')
        require(meta.get('model_name') not in POINT_ONLY_NAMES or kind == 'point_only',
                'Baseline deterministica dichiarata probabilistica.')
    with np.load(path, allow_pickle=False) as z:
        ids = z['sample_ids'].tolist()
        p = z['y_pred'].astype(np.float64)
        y = z['y_true'].copy()
        mask = z['target_valid'].copy()
        if not legacy:
            keys = [k for k in ('last_clear_target_raw','last_clear_raw') if k in z.files]
            require(len(keys) == 1, 'Anchor raw mancante o ambiguo.')
            anchor = z[keys[0]].astype(np.float64)
    digest = hashlib.sha256(''.join(i + '\n' for i in ids).encode()).hexdigest()
    require(len(ids) == len(set(ids)) == expected['n_windows'] and digest == expected['ids_sha256'], 'ID predizioni non conformi.')
    allowed_q = (3,) if legacy or kind == 'probabilistic' else (1,3)
    require(p.ndim == 4 and p.shape[:3] == (len(ids),3,3) and p.shape[-1] in allowed_q
            and y.shape == mask.shape == p.shape[:-1], 'Shape non conforme.')
    require(np.isfinite(p).all() and (np.diff(p, axis=-1) >= 0).all(), 'Quantili non finiti o non ordinati.')
    require(((mask == 0) | (mask == 1)).all() and mask.any(), 'Maschera non valida.')
    m = mask.astype(bool)
    require(np.isfinite(y[m]).all(), 'Target valido non finito.')

    if legacy:
        yt, yp = y[m].astype(np.float64), p[m]
        error = yt[:, None] - yp
        q = np.array([.1, .5, .9])
        metrics = {'mae': np.mean(np.abs(error[:, 1])), 'rmse': np.sqrt(np.mean(error[:, 1]**2)),
                   'crps_quantile_approx': 2*np.maximum(q*error, (q-1)*error).mean(),
                   'picp': np.mean((yt >= yp[:, 0]) & (yt <= yp[:, 2])),
                   'mpiw': np.mean(yp[:, 2]-yp[:, 0])}
        _check_metric_values(overall, metrics, 'legacy/overall')
        # Se presente, il vecchio CRPS era l'alias WIS.
        if 'crps' in overall:
            _check_metric_values(overall, {'crps': metrics['crps_quantile_approx']}, 'legacy/overall')
        return ids, y, mask, p

    require(anchor.shape == (len(ids),3) and not np.isinf(anchor).any(), 'Anchor raw non conforme.')
    transport_q = [.5] if p.shape[-1] == 1 else [.1,.5,.9]
    require(meta.get('prediction_quantiles') == transport_q, 'Griglia di trasporto non coerente.')
    if kind == 'point_only':
        require(np.array_equal(p[...,0], p[...,-1]), 'Forecast point-only non degenere.')
        pm = p[..., :1]
        require(report.get('quantiles') == [.5], 'Griglia di metriche point-only non coerente.')
    else:
        pm = p
        require(report.get('quantiles') == [.1,.5,.9], 'Griglia di metriche probabilistiche non coerente.')

    last = np.broadcast_to(anchor[:,None,:], y.shape)
    by_target = report.get('by_target', {})
    names = ('NDVI','GNDVI','EVI')
    require(set(by_target) == set(names), 'Metriche per VI mancanti o inattese.')
    slices = [(overall, y, pm, m, last, 'overall')]
    slices.extend((by_target[name], y[:,:,j], pm[:,:,j,:], m[:,:,j], last[:,:,j], name)
                  for j,name in enumerate(names))
    step_keys = tuple(f'step_{i+1}' for i in range(3))
    by_step, by_st = report.get('by_step',{}), report.get('by_step_and_target',{})
    require(set(by_step)==set(by_st)==set(step_keys), 'Breakdown step mancanti o inattesi.')
    for i, step in enumerate(step_keys):
        require(set(by_st[step])==set(names), f'Breakdown per VI non conforme: {step}')
        slices.append((by_step[step], y[:,i,:], pm[:,i,:,:], m[:,i,:], last[:,i,:], step))
        slices.extend((by_st[step][name], y[:,i,j], pm[:,i,j,:], m[:,i,j], last[:,i,j], f'{step}/{name}')
                      for j,name in enumerate(names))
    target_metrics = []
    for obs, yy, pp, mm, ll, label in slices:
        metrics = _independent_metrics(yy, pp, mm, ll, kind)
        if counts_schema == WINDOW_COUNTS_SCHEMA:
            effective = mm & (np.abs(yy) <= 1.0)
            metrics.update(n_windows_population=len(yy), n_windows_evaluated=count_windows(effective))
        else:
            require(not any(key in obs for key in WINDOW_COUNT_FIELDS), 'Conteggi delle finestre senza schema.')
        if kind == 'point_only':
            require(set(obs) == set(metrics), f'Metriche non puntuali o schema inatteso: {label}')
        else:
            require('crps_quantile_approx' not in obs, f'Alias storico: {label}')
        _check_metric_values(obs, metrics, label)
        if label in names:
            target_metrics.append(metrics)
    macro = {}
    for key in target_metrics[0]:
        vals = [row[key] for row in target_metrics]
        if key in ('n_items','n_valid','n_mase_valid'):
            macro[key] = sum(vals)
        elif key in ('n_windows', 'n_windows_population'):
            macro[key] = len(y)
        elif key == 'n_windows_evaluated':
            macro[key] = count_windows(m & (np.abs(y) <= 1.0))
        else:
            finite = [v for v in vals if np.isfinite(v)]
            macro[key] = float(np.mean(finite)) if finite else float('nan')
    observed_macro = report.get('macro_overall',{})
    require(set(observed_macro)==set(macro), 'Schema macro-overall non conforme.')
    _check_metric_values(observed_macro, macro, 'macro_overall')
    return ids, y, mask, p
