"""Verify A.5.2.2 exports for the course snapshot, not predictive performance."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from eda_a521 import EXPECTED_COUNTS, EXPECTED_HASH, EXPECTED_FIT_HASH


def verify(root):
    m=json.loads((root/'summary.json').read_text(encoding='utf-8'))
    assert m['partition_counts']==EXPECTED_COUNTS
    assert m['split_sha256']==EXPECTED_HASH and m['fit_ids_sha256']==EXPECTED_FIT_HASH
    r=m['reconstruction']; assert r['raw_acquisition_rows']==488856 and r['unique_acquisition_keys']==363990
    assert r['repeated_rows_beyond_first']==r['history_target_shared_keys']==124866
    assert not any(r['conflicting_keys_per_index'].values())
    assert not any(r['history_target_max_difference'].values())
    assert m['valid_origin_target_index_pairs']==733284
    assert m['joint_change_pairs_complete']==263534
    a=pd.read_csv(root/'forecast_by_step_lag.csv'); s=pd.read_csv(root/'forecast_by_step.csv')
    x=pd.read_csv(root/'forecast_by_elapsed.csv'); lag=pd.read_csv(root/'exact_lags.csv')
    assert len(s)==9 and len(lag)==42
    assert len(a.drop_duplicates(['step','index','lag_days']))==len(a)
    for _, row in s.iterrows():
        q=a[(a.step==row.step)&(a['index']==row['index'])]
        assert q.n.sum()==row.n==81476
        np.testing.assert_allclose(np.average(q.mae, weights=q.n),row.mae,rtol=0,atol=1e-12)
        np.testing.assert_allclose(np.sqrt(np.average(q.rmse**2,weights=q.n)),row.rmse,rtol=0,atol=1e-12)
    for index, sub in x.groupby('index'):
        assert sub.n.sum()==244428
        q=s[s['index']==index]
        np.testing.assert_allclose(np.average(sub.mae,weights=sub.n),np.average(q.mae,weights=q.n),rtol=0,atol=1e-12)
    assert lag.n_pairs.le(363990).all() and lag.pearson_pooled.abs().le(1).all() and lag.pearson_within_csv.abs().le(1).all()
    assert lag[lag.lag_days==5].n_pairs.eq(263534).all()
    season=pd.read_csv(root/'seasonality_2018.csv'); assert list(season.month)==list(range(1,13))
    assert season.n_acquisitions.sum()==m['seasonality']['n_unique_acquisitions']==215589
    assert season.n_fixed_areas.eq(m['seasonality']['n_fixed_areas']).all()
    for fn in ('cross_index_levels.csv','cross_index_changes_5d.csv'):
        a=pd.read_csv(root/fn,index_col=0).to_numpy(); assert a.shape==(3,3)
        np.testing.assert_allclose(a,a.T); np.testing.assert_allclose(a.diagonal(),np.ones(3)); assert np.linalg.eigvalsh(a).min()>=-1e-10
    print('OK: split hashes, reconstruction, counts, weighted MAE/RMSE, lags, seasonality, correlation matrices')
    print('VALIDAZIONE A.5.2.2 COMPLETATA')

if __name__=='__main__':
    p=argparse.ArgumentParser(allow_abbrev=False); p.add_argument('--results',required=True,type=Path); verify(p.parse_args().results)
