"""Fixture sintetiche NPZ condivise dalle regressioni di preprocessing."""
import json
from pathlib import Path

import numpy as np

from src import config
from src.preprocessing.splitting import SplitPolicy


def example(n_history=5, n_future=4, value=2.0):
    """Tre osservazioni storiche, tre giorni target e un buco meteo."""
    h = np.full((n_history, 21), value, dtype=np.float32)
    f = np.full((n_future, 21), value + 1, dtype=np.float32)
    h[:, 18:] = np.nan
    h[[0, 2, n_history - 1], 18:] = np.array([.2, .4, .1], dtype=np.float32)
    f[:, 18:] = np.nan
    h[1, 0] = np.nan
    h[1, 3] = np.nan
    f[0, 0] = np.nan
    t = np.tile(np.array([.3, .5, .2], dtype=np.float32), (3, 1))
    pos = np.array([0, 1, n_future - 1], dtype=np.int64)
    return h, f, t, pos


def object_array(items):
    out = np.empty(len(items), dtype=object)
    for i, x in enumerate(items):
        out[i] = x
    return out


def write_area(root: Path, area: str, dates, *, include_target=True, include_meta=True):
    root.mkdir(parents=True, exist_ok=True)
    hs, fs, ts, pos, hds, fds, tds, records = [], [], [], [], [], [], [], []
    for i, start in enumerate(dates):
        h, f, t, po = example(value=float(i + 2))
        hd = np.datetime64(start) + np.arange(len(h)).astype('timedelta64[D]')
        fd = hd[-1] + np.arange(1, len(f) + 1).astype('timedelta64[D]')
        td = fd[po]
        hs.append(h); fs.append(f); ts.append(t); pos.append(po)
        hds.append(hd.astype(str)); fds.append(fd.astype(str)); tds.append(td.astype(str))
        records.append(dict(area=area, csv=f'{area}_{i}.csv', climate='Csa',
                            history_start=str(hd[0]), history_end=str(hd[-1]),
                            future_start=str(td[0]), future_end=str(td[-1])))
    payload = dict(history=object_array(hs), future=object_array(fs),
                   history_mask=object_array([~np.isfinite(x) for x in hs]),
                   future_mask=object_array([~np.isfinite(x) for x in fs]),
                   history_timestamps=object_array(hds), future_timestamps=object_array(fds),
                   target_timestamps=np.stack(tds), climate=np.array(['Csa'] * len(hs)),
                   future_target_positions=np.stack(pos))
    if include_target:
        payload.update(target=np.stack(ts), target_mask=~np.isfinite(np.stack(ts)))
    np.savez(root / f'{area}.npz', **payload)
    if include_meta:
        (root / f'{area}.json').write_text(json.dumps(dict(area=area, feature_names=config.FEATURE_NAMES,
            target_names=config.TARGET_NAMES, metadata_records=records)), encoding='utf-8')
    return payload


def synthetic_policy(train_dir, areas, *, cutoff, val_start, counts=None, pattern=None):
    """Policy temporale per i dati sintetici gia' scritti in train_dir: primo seed per cui la
    divisione selection/calibration produce i conteggi (fit, selection, calibration) voluti
    oppure, se indicata, la sequenza esatta di partizioni `pattern` (aree in ordine alfabetico)."""
    records = [(f"{a}.npz" if not a.endswith(".npz") else a, i, r)
               for a in sorted(areas)
               for i, r in enumerate(json.loads((Path(train_dir) / f"{Path(a).stem}.json").read_text())["metadata_records"])]
    for seed in range(10000):
        policy = SplitPolicy(frozenset(areas), cutoff, val_start, seed=seed)
        parts = [policy.classify(a, i, r["history_start"], r["future_end"]) for a, i, r in records]
        if pattern is not None:
            if parts[:len(pattern)] == list(pattern):
                return policy
        elif tuple(parts.count(p) for p in ("fit", "selection", "calibration")) == tuple(counts):
            return policy
    raise AssertionError("Nessun seed con i conteggi richiesti.")
