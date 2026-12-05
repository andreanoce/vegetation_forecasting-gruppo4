"""A.5.2.2: temporal dynamics in fit only, on trusted course NPZ files.
No ID/OOD or future_noise. No changes to the dataset or pipeline.
Reconstruction uses both history and target only for retrospective EDA,
not as inputs for any predictive model.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from eda_a521 import (iter_areas, FEATURES, TARGETS, HOLD, CUTOFF, VAL_START,
                     EXPECTED_COUNTS, EXPECTED_HASH, EXPECTED_FIT_HASH)

NAMES = ['NDVI', 'GNDVI', 'EVI']
LAGS = range(5, 71, 5)
KEY = ['area', 'source_csv', 'date']
GROUP = ['area', 'source_csv']
TOL = 1e-6


def corr(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if len(x) < 2:
        return np.nan
    x, y = x - x.mean(), y - y.mean()
    den = np.sqrt(np.dot(x, x) * np.dot(y, y))
    return float(np.dot(x, y) / den) if den else np.nan


def extract(src):
    obs, forecasts = [], []
    counts = Counter()
    fp, fh = hashlib.sha256(), hashlib.sha256()
    for number, (area, npz, meta) in enumerate(iter_areas(src), 1):
        assert meta['area'] == area and meta['feature_names'] == FEATURES and meta['target_names'] == TARGETS
        with np.load(npz, allow_pickle=True) as z:
            h, hm, hd, fd, td, t, tm, cl, po = (z[k] for k in ('history','history_mask','history_timestamps','future_timestamps','target_timestamps','target','target_mask','climate','future_target_positions'))
        assert len(h) == len(meta['metadata_records'])
        for i, record in enumerate(meta['metadata_records']):
            hs, fs, ts = (np.asarray(a[i], dtype='datetime64[D]') for a in (hd, fd, td))
            part = 'val_s' if area in HOLD else 'fit' if max(ts[-1], fs[-1]) < CUTOFF else 'val_t' if hs[0] >= VAL_START else 'excluded'
            counts[part] += 1
            fp.update(f'{area}.npz:{i}:{part}\n'.encode())
            if part != 'fit':
                continue
            fh.update(f'{area}.npz:{i}:fit\n'.encode())
            assert np.array_equal(fs[po[i]], ts) and fs[-1] == ts[-1]
            assert record['area'] == area and record['climate'] == str(cl[i])
            csv, climate = record['csv'], str(cl[i])
            x = np.asarray(h[i], dtype=np.float64)[:, 18:]
            m = np.asarray(hm[i], dtype=bool)[:, 18:]
            y = np.asarray(t[i], dtype=np.float64)
            ym = np.asarray(tm[i], dtype=bool)
            assert x.shape == m.shape and y.shape == ym.shape == (3, 3)
            x = np.where(~m & np.isfinite(x), x, np.nan)
            y = np.where(~ym & np.isfinite(y), y, np.nan)
            clear = np.isfinite(x).any(axis=1)
            for d, v in zip(hs[clear], x[clear]):
                obs.append((area, csv, int(d.astype(int)), 'history', climate, *v))
            for d, v in zip(ts, y):
                obs.append((area, csv, int(d.astype(int)), 'target', climate, *v))
            last, last_day = np.full(3, np.nan), np.full(3, np.nan)
            for j in range(3):
                indices = np.flatnonzero(np.isfinite(x[:, j]))
                if indices.size:
                    k = indices[-1]
                    last[j], last_day[j] = x[k, j], int(hs[k].astype(int))
            for step, (d, v) in enumerate(zip(ts, y), 1):
                for j, index in enumerate(NAMES):
                    if np.isfinite(last[j]) and np.isfinite(v[j]):
                        days = int(d.astype(int)) - int(last_day[j])
                        assert days > 0
                        forecasts.append((area, csv, climate, step, index, days, last[j], v[j]))
        if number % 20 == 0:
            print('Aree lette:', number, flush=True)
    assert dict(counts) == EXPECTED_COUNTS, counts
    assert fp.hexdigest() == EXPECTED_HASH and fh.hexdigest() == EXPECTED_FIT_HASH
    observations = pd.DataFrame(obs, columns=KEY + ['side', 'climate'] + NAMES)
    origins = pd.DataFrame(forecasts, columns=GROUP + ['climate', 'step', 'index', 'lag_days', 'last', 'target'])
    return observations, origins, {'partition_counts': dict(counts), 'split_sha256': fp.hexdigest(), 'fit_ids_sha256': fh.hexdigest()}


def reconstruct(obs):
    """One acquisition per area/CSV/date, exclude conflicting components only."""
    gr = obs.groupby(KEY, sort=True, observed=True)
    lo, hi, av = gr[NAMES].min(), gr[NAMES].max(), gr[NAMES].mean()
    conflicts = (hi - lo) > TOL
    av = av.mask(conflicts)
    sizes = gr.size()
    assert gr.climate.nunique().max() == 1
    av['climate'] = gr.climate.first()
    av = av.reset_index()
    hv = obs[obs.side == 'history'].groupby(KEY)[NAMES].mean()
    tv = obs[obs.side == 'target'].groupby(KEY)[NAMES].mean()
    common = hv.index.intersection(tv.index)
    delta = (hv.loc[common] - tv.loc[common]).abs()
    return av, {'raw_acquisition_rows': len(obs), 'unique_acquisition_keys': len(av),
                'repeated_rows_beyond_first': int((sizes - 1).sum()),
                'keys_with_multiple_rows': int((sizes > 1).sum()),
                'history_target_shared_keys': len(common),
                'conflicting_keys_per_index': {j: int(conflicts[j].sum()) for j in NAMES},
                'max_range_per_index': {j: float((hi-lo)[j].max()) for j in NAMES},
                'history_target_max_difference': {j: float(delta[j].max()) for j in NAMES},
                'excluded_conflicts_tolerance': TOL}


def lag_profile(acq):
    rows = []
    left = acq[KEY + NAMES]
    for lag in LAGS:
        right = left.copy(); right['date'] -= lag
        pairs = left.merge(right, on=KEY, suffixes=('_x', '_y'), validate='one_to_one')
        for name in NAMES:
            x, y = name+'_x', name+'_y'
            p = pairs[GROUP + [x, y]].dropna().copy()
            d = (p[y]-p[x]).to_numpy(dtype=np.float64)
            g = p.groupby(GROUP, observed=True, sort=False)
            sizes = g[x].transform('size'); centers = g[[x,y]].transform('mean')
            multi = sizes >= 2
            dd = (p.loc[multi,[x,y]] - centers.loc[multi,[x,y]])
            rows.append(dict(index=name, lag_days=lag, n_pairs=len(p), n_csv_groups=g.ngroups,
                             pearson_pooled=corr(p[x], p[y]), pearson_within_csv=corr(dd[x], dd[y]),
                             n_pairs_within=int(multi.sum()), n_groups_within=int((g.size()>=2).sum()),
                             mae_change=float(np.mean(np.abs(d))) if len(d) else np.nan,
                             rms_change=float(np.sqrt(np.mean(d*d))) if len(d) else np.nan,
                             median_abs_change=float(np.median(np.abs(d))) if len(d) else np.nan))
    return pd.DataFrame(rows)


def origin_profile(origins):
    d=origins.copy()
    d['residual']=d.target-d['last']; d['absolute_change']=d.residual.abs(); d['squared_change']=d.residual**2
    rows=[]
    for keys, sub in d.groupby(['step','index','lag_days'], sort=True):
        rows.append(dict(zip(['step','index','lag_days'],keys),n=len(sub),mae=sub.absolute_change.mean(),rmse=np.sqrt(sub.squared_change.mean()),bias=sub.residual.mean(),corr=corr(sub['last'],sub.target)))
    bylag=pd.DataFrame(rows)
    step = d.groupby(['step','index']).agg(n=('lag_days','size'),mean_days=('lag_days','mean'),median_days=('lag_days','median'),mae=('absolute_change','mean'),mse=('squared_change','mean'),bias=('residual','mean')).reset_index()
    step['rmse']=np.sqrt(step.pop('mse'))
    d['elapsed_bin']=pd.cut(d.lag_days,[0,5,10,15,20,25,30,40,50,np.inf],labels=['1-5','6-10','11-15','16-20','21-25','26-30','31-40','41-50','51+'])
    elapsed=d.groupby(['elapsed_bin','index'],observed=True).agg(n=('lag_days','size'),mae=('absolute_change','mean'),mse=('squared_change','mean'),bias=('residual','mean')).reset_index()
    elapsed['rmse']=np.sqrt(elapsed.pop('mse'))
    return bylag, step, elapsed


def seasonality(acq):
    d=acq.copy(); dates=pd.to_datetime(d.date,unit='D'); d['year'],d['month']=dates.dt.year,dates.dt.month
    full=d[d.year==2018].dropna(subset=NAMES).copy()
    coverage=full.groupby('area').month.nunique()
    am=full.groupby(['area','month']).agg(n=('date','size'),**{j:(j,'mean') for j in NAMES}).reset_index()
    qualified=am[am.n>=10].groupby('area').month.nunique(); common=sorted(qualified[qualified==12].index.tolist())
    fixed=am[am.area.isin(common)]
    assert len(common)>0 and fixed.groupby('month').area.nunique().eq(len(common)).all()
    summary=full.groupby('month').agg(n_acquisitions=('date','size'),n_areas=('area','nunique'),**{j:(j,'mean') for j in NAMES}).reset_index()
    summary=summary.merge(fixed.groupby('month')[NAMES].mean().add_suffix('_fixed_area_mean').reset_index(),on='month',validate='one_to_one')
    summary['n_fixed_areas']=len(common)
    return summary, am, {'full_year':2018,'n_unique_acquisitions':len(full),'n_areas':len(coverage),'n_fixed_areas':len(common),'fixed_areas':common,'min_acquisitions_per_area_month':10}


def main(src,out):
    obs,origins,manifest=extract(src)
    acq,reconstruction=reconstruct(obs)
    print('Acquisizioni ricostruite:',reconstruction,flush=True)
    del obs
    lag=lag_profile(acq); print('Lag esatti completati.',flush=True)
    bylag,step,elapsed=origin_profile(origins)
    season,area_month,season_meta=seasonality(acq)
    levels=acq[NAMES].corr()
    x=acq[KEY+NAMES]; y=x.copy(); y['date']-=5
    xy=x.merge(y,on=KEY,suffixes=('_x','_y'),validate='one_to_one')
    changes=pd.DataFrame({j:xy[j+'_y']-xy[j+'_x'] for j in NAMES}); joint=changes.corr()
    for df,name in [(lag,'exact_lags'),(bylag,'forecast_by_step_lag'),(step,'forecast_by_step'),(elapsed,'forecast_by_elapsed'),(season,'seasonality_2018'),(area_month,'area_month_2018')]:
        df.to_csv(out/(name+'.csv'),index=False)
    levels.to_csv(out/'cross_index_levels.csv'); joint.to_csv(out/'cross_index_changes_5d.csv')
    manifest.update({'scope':'fit only for value analysis; all train timestamps read for split fingerprint', 'source':str(src), 'reconstruction':reconstruction, 'seasonality':season_meta, 'valid_origin_target_index_pairs':len(origins),'joint_change_pairs_complete':int(changes.notna().all(axis=1).sum()),'lag_pairs':'exact day lags, unique area/CSV/date; pooled correlations and within-CSV centered correlations, latter only groups with >=2 pairs', 'note':'Retrospective EDA; no data reconstruction across source CSVs; no model inputs from future targets; no significance tests.'})
    (out/'summary.json').write_text(json.dumps(manifest,indent=2,allow_nan=False),encoding='utf-8')
    print('Lag selezionati:'); print(lag[lag.lag_days.isin([5,10,20,30,60])].round(5).to_string(index=False))
    print('Persistenza per step:'); print(step.round(5).to_string(index=False))
    print('Stagionalita 2018:',season_meta); print(season.round(5).to_string(index=False))
    print('Correlazione livelli:'); print(levels.round(5)); print('Correlazione variazioni a 5 giorni:');print(joint.round(5))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument('--data',required=True,type=Path);parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    main(args.data,args.out)
