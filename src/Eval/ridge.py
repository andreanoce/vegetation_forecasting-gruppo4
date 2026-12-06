"""P.5.3: Ridge residuale in scala originale, feature causali e banca OOF fit-only."""
from __future__ import annotations

from collections import Counter
import hashlib

import numpy as np

Q = (.1, .5, .9)
ALPHA = .001
INDEX = ('NDVI', 'GNDVI', 'EVI')
WEATHER = ('wind', 'humidity', 'solar_irradiance', 'rainfall', 'pressure',
           'avg_temperature', 'min_temperature', 'max_temperature')
SEGMENTS = ('history_older', 'history_last5', 'future_prefix', 'future_last5')
H = tuple(f'vi_{s}_{v}' for s in (1, 2, 3) for v in INDEX) + (
    'history_gap12', 'history_gap23', 'lead_days')
W = H + tuple(f'{s}_missing_{v}' for s in SEGMENTS for v in WEATHER) + tuple(
    f'{s}_mean_{v}' for s in SEGMENTS[2:] for v in WEATHER)
FEATURES = {'history': H, 'weather_future': W}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def summarize(x):
    """Media osservata e quota mancante; non usare riempimento futuro."""
    valid = np.isfinite(x)
    n = valid.sum(axis=0)
    if not len(x):
        return np.full(x.shape[1], np.nan), np.ones(x.shape[1])
    mean = np.divide(np.where(valid, x, 0).sum(axis=0, dtype=np.float64), n,
                     out=np.full(x.shape[1], np.nan), where=n > 0)
    return mean, 1 - n / len(x)


def window_features(history, future, history_mask, future_mask, positions):
    """Solo input validati da RawWindow; nessuna etichetta, data futura o clima.

    La Foundation verifica timeline giornaliera consecutiva: le differenze di
    posizione equivalgono a giorni. Replica H e HM+W_F di A.5.2.3/6.
    """
    h, f = np.asarray(history), np.asarray(future)
    hm, fm = np.asarray(history_mask), np.asarray(future_mask)
    pos = np.asarray(positions)
    require(h.ndim == f.ndim == 2 and h.shape[1] == 21 and f.shape[1] in (18, 21)
            and hm.shape == h.shape and fm.shape == f.shape
            and hm.dtype == fm.dtype == np.bool_, 'RawWindow incompatibile.')
    require(pos.shape == (3,) and np.issubdtype(pos.dtype, np.integer)
            and pos[0] >= 0 and pos[-1] == len(f)-1 and (np.diff(pos)>0).all(),
            'Posizioni target non valide.')
    vi = np.where(~hm[:, 18:21] & np.isfinite(h[:, 18:21]), h[:, 18:21], np.nan)
    clear = np.flatnonzero(np.isfinite(vi).any(axis=1))
    require(len(clear) == 3, 'Servono tre acquisizioni storiche.')
    # Ancora della persistenza: last_observation() dello script ufficiale dei docenti.
    from src.Eval import official
    from src.config import FEATURE_NAMES
    last = official.last_observation([h], [hm], FEATURE_NAMES)[0]
    h8 = np.where(~hm[:, :8] & np.isfinite(h[:, :8]), h[:, :8], np.nan)
    f8 = np.where(~fm[:, :8] & np.isfinite(f[:, :8]), f[:, :8], np.nan)
    _, oldmask = summarize(h8[:-5])
    _, recentmask = summarize(h8[-5:])
    rows = []
    for p in pos:
        prefix = f8[:p+1]
        m1, a1 = summarize(prefix)
        m2, a2 = summarize(prefix[-5:])
        rows.append(np.r_[vi[clear].ravel(), np.diff(clear), p+1,
                          oldmask, recentmask, a1, a2, m1, m2])
    return np.asarray(rows, dtype=np.float32), last.astype(np.float32)


def checked_arrays(x, last, y=None, valid=None):
    x, last = np.asarray(x, dtype=np.float64), np.asarray(last, dtype=np.float64)
    require(x.ndim == 3 and x.shape[1] == 3 and x.shape[2] in (len(H), len(W))
            and last.shape == (len(x), 3) and len(x)>0 and not np.isinf(x).any()
            and not np.isinf(last).any(), 'Feature o anchor non validi.')
    if y is None:
        return x, last
    y, valid = np.asarray(y, dtype=np.float64), np.asarray(valid)
    require(y.shape == valid.shape == (len(x), 3, 3) and ((valid == 0)|(valid == 1)).all()
            and np.isfinite(y[valid.astype(bool)]).all(), 'Target/maschere incompatibili.')
    return x, last, y, valid.astype(bool)


def fit_ridge(x, last, y, valid):
    """Tre regressioni multi-output; maschere per indice, intercept non penalizzato.

    Standardizzazione stimata solo sulle righe del training del fold; le NaN
    sono imputate con media del training (zero dopo centering). Per target
    mancanti, fit per indice sui soli residui validi. Snapshot ufficiale completo.
    """
    x, last, y, valid = checked_arrays(x, last, y, valid)
    n, _, d = x.shape
    fallback = np.empty(3)
    for j in range(3):
        yy = y[..., j][valid[..., j]]
        require(len(yy)>0, 'Nessun target valido per indice.')
        fallback[j] = yy.mean()
    anchor = np.where(np.isfinite(last), last, fallback)
    mu, sd = np.zeros((3, d)), np.ones((3, d))
    beta, bias, counts = np.zeros((3, d, 3)), np.zeros((3, 3)), np.zeros((3, 3), dtype=int)
    for s in range(3):
        xx = x[:, s]
        observed = np.isfinite(xx)
        nn = observed.sum(axis=0)
        mu[s] = np.divide(np.where(observed, xx, 0).sum(axis=0), nn,
                          out=np.zeros(d), where=nn>0)
        z = np.where(observed, xx-mu[s], 0)
        scale = np.sqrt(np.mean(z*z, axis=0))
        sd[s] = np.where(scale>1e-12, scale, 1)
        z /= sd[s]
        for j in range(3):
            mask = valid[:, s, j] & np.isfinite(last[:, j])
            counts[s, j] = mask.sum()
            require(mask.any(), 'Nessun residuo valido per step/indice.')
            a = z[mask]
            r = y[mask, s, j]-anchor[mask, j]
            am, rm = a.mean(axis=0), r.mean()
            c = a-am
            gram = c.T@c
            gram.flat[::d+1] += ALPHA*len(c)
            beta[s, :, j] = np.linalg.solve(gram, c.T@(r-rm))
            bias[s, j] = rm-am@beta[s, :, j]
    return {'mu': mu.tolist(), 'sd': sd.tolist(), 'beta': beta.tolist(),
            'bias': bias.tolist(), 'fallback': fallback.tolist(), 'counts': counts.tolist(),
            'alpha_per_row': ALPHA, 'feature_names': list(H if d == len(H) else W)}


def predict_point(model, x, last):
    """Forward non supervisionato; se manca l'anchor, fallback esatto alla media fit."""
    x, last = checked_arrays(x, last)
    n, _, d = x.shape
    mu, sd, beta, bias, fallback = (np.asarray(model[k], dtype=np.float64) for k in
                                   ('mu', 'sd', 'beta', 'bias', 'fallback'))
    require(model['feature_names'] == list(H if d == len(H) else W) and model['alpha_per_row'] == ALPHA
            and mu.shape == sd.shape == (3, d) and beta.shape == (3, d, 3)
            and bias.shape == (3, 3) and fallback.shape == (3,) and (sd>0).all()
            and all(np.isfinite(v).all() for v in (mu, sd, beta, bias, fallback)), 'Modello Ridge non valido.')
    z = np.where(np.isfinite(x), x-mu, 0)/sd
    point = last[:, None, :] + np.einsum('nsd,sdj->nsj', z, beta)+bias
    point = np.where(np.isfinite(last[:, None, :]), point, fallback)
    require(point.shape == (n, 3, 3) and np.isfinite(point).all(), 'Predizioni non finite.')
    return point


def spatial_folds(areas):
    """Stesso bilanciamento greedy di A.5.2.3, nessuna etichetta consultata."""
    a = np.asarray(areas, dtype=str)
    sizes = Counter(a.tolist())
    require(len(sizes)>=3, 'OOF richiede almeno tre aree fit.')
    groups, loads = [[], [], []], [0, 0, 0]
    for area, count in sorted(sizes.items(), key=lambda item: (-item[1], item[0])):
        k = int(np.argmin(loads))
        groups[k].append(area)
        loads[k] += count
    return [np.isin(a, group) for group in groups]


def hash_ids(ids):
    return hashlib.sha256(''.join(str(i)+'\n' for i in ids).encode()).hexdigest()


def fit_oof(x, last, y, valid, areas, ids):
    """Ogni residuo proviene da un modello che non ha visto l'area della finestra."""
    x, last, y, valid = checked_arrays(x, last, y, valid)
    areas, ids = np.asarray(areas, dtype=str), np.asarray(ids, dtype=str)
    require(areas.shape == ids.shape == (len(x),) and len(set(ids)) == len(x), 'ID o aree non validi.')
    oof = np.full(y.shape, np.nan)
    coverage, records = np.zeros(len(x), int), []
    for k, te in enumerate(spatial_folds(areas), 1):
        tr = ~te
        model = fit_ridge(x[tr], last[tr], y[tr], valid[tr])
        oof[te] = predict_point(model, x[te], last[te])
        coverage += te
        records.append({'fold': k, 'n_train': int(tr.sum()), 'n_test': int(te.sum()),
                        'train_areas': sorted(set(areas[tr])), 'test_areas': sorted(set(areas[te])),
                        'train_ids_sha256': hash_ids(ids[tr]), 'test_ids_sha256': hash_ids(ids[te])})
    require((coverage==1).all() and np.isfinite(oof).all(), 'Copertura OOF incompleta.')
    bank, counts = np.empty((3, 3, 3)), np.zeros((3, 3), int)
    for s in range(3):
        for j in range(3):
            m = valid[:, s, j] & np.isfinite(last[:, j])
            err = y[m, s, j]-oof[m, s, j]
            require(len(err)>0, 'Banca OOF vuota.')
            bank[s, j] = np.quantile(err, Q)
            counts[s, j] = len(err)
    return {'quantiles': list(Q), 'offsets': bank.tolist(), 'counts': counts.tolist(),
            'folds': records, 'fit_ids_sha256': hash_ids(ids)}


def predict_quantiles(model, x, last, bank=None):
    point = predict_point(model, x, last)
    offsets = np.zeros((3, 3, 3)) if bank is None else np.asarray(bank['offsets'], dtype=np.float64)
    require(offsets.shape == (3, 3, 3) and np.isfinite(offsets).all() and (np.diff(offsets, axis=-1)>=0).all()
            and (bank is None or bank['quantiles'] == list(Q)), 'Banca quantili non valida.')
    pred = point[..., None]+offsets
    # Per un indice senza anchor, non attribuire artificialmente la distribuzione
    # dei residui condizionati all'anchor: fallback puntuale esplicito.
    pred = np.where(np.isfinite(np.asarray(last)[:, None, :, None]), pred, point[..., None])
    require(np.isfinite(pred).all() and (np.diff(pred, axis=-1)>=0).all(), 'Output Ridge non valido.')
    return pred
