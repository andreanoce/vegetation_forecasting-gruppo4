"""Verify A.5.2.3 exports and numerical guards on the course snapshot."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from eda_a521 import EXPECTED_COUNTS, EXPECTED_HASH, EXPECTED_FIT_HASH
from eda_a523 import MAIN, VARIANTS, COLS, HCM, W, WEATHER, NAMES, corr_from, transform, verify_causality

def same(x,y):
    np.testing.assert_allclose(x,y,rtol=1e-10,atol=1e-12)

def check_reduction(table,source,keys):
    sums=['n','sum_abs','sum_sq','sum_error']
    a=table.set_index(keys).sort_index();b=source.groupby(keys,observed=True)[sums].sum().sort_index()
    assert a.index.is_unique and a.index.equals(b.index)
    same(a[sums],b[sums]);same(a.mae,a.sum_abs/a.n);same(a.rmse,np.sqrt(a.sum_sq/a.n));same(a.bias_y_minus_pred,a.sum_error/a.n)

def verify(root, reference=None):
    m=json.loads((root/'summary.json').read_text(encoding='utf-8'))
    assert m['partition_counts']==EXPECTED_COUNTS and m['split_sha256']==EXPECTED_HASH and m['fit_ids_sha256']==EXPECTED_FIT_HASH
    assert m['n_fit_windows']==81476 and m['n_features_total']==len(COLS)
    assert m['variants']=={k:len(v) for k,v in VARIANTS.items()}
    s=[f for f in m['folds'] if f['protocol']=='spatial'];t=[f for f in m['folds'] if f['protocol']=='temporal'];assert len(s)==3 and len(t)==1
    assert sum(f['n_test'] for f in s)==81476
    assert len(set().union(*(set(f['test_areas']) for f in s)))==76==sum(len(f['test_areas']) for f in s)
    for f in s: assert f['shared_areas']==0 and not set(f['train_areas'])&set(f['test_areas']) and f['n_train']+f['n_test']==81476
    f=t[0];assert f['train_end']<'2019-01-01' and f['test_start']>='2019-01-08' and f['n_train']+f['n_test']+f['n_excluded']==81476
    a=pd.read_csv(root/'metrics_by_fold.csv',dtype={'fold':str});p=pd.read_csv(root/'metrics_by_step.csv');o=pd.read_csv(root/'metrics_overall.csv');areas=pd.read_csv(root/'metrics_by_area.csv');l=pd.read_csv(root/'metrics_by_lead.csv');macro=pd.read_csv(root/'macro_area.csv');r=pd.read_csv(root/'weather_correlations.csv');c=pd.read_csv(root/'correlation_stats_by_fold.csv',dtype={'fold':str})
    assert set(a.variant)==set(VARIANTS)|{'persistence'} and len(a)==4*9*(1+len(VARIANTS))
    for f in m['folds']:
        sub=a[(a.protocol==f['protocol'])&(a.fold==f['fold'])];assert sub.n.eq(f['n_test']).all()
    keys=['protocol','step','index','variant'];check_reduction(p,a,keys);check_reduction(o,a,['protocol','variant']);check_reduction(p[p.variant.isin(MAIN)],areas,keys)
    check_reduction(o[o.variant.isin(MAIN)],l,['protocol','variant'])
    a_macro=areas.groupby(keys).agg(n_areas=('area','nunique'),mae_macro_area=('mae','mean'),rmse_macro_area=('rmse','mean')).sort_index()
    assert a_macro.index.equals(macro.set_index(keys).sort_index().index);same(a_macro,macro.set_index(keys).sort_index()[a_macro.columns])
    # Persistence cross-check vs A.5.2.2 (published rounded values).
    expected=np.array([[.05002,.04471,.04657],[.06318,.05107,.05722],[.07685,.05893,.06941]])
    persist=p[(p.protocol=='spatial')&(p.variant=='persistence')].pivot(index='step',columns='index',values='mae')[NAMES].to_numpy()
    np.testing.assert_allclose(persist,expected,rtol=0,atol=5.1e-6)
    assert len(r)==2*9*len(WEATHER)*4*2
    ckeys=['protocol','step','index','feature','kind'];sc=['n','sx','sy','sxx','syy','sxy'];q=c.groupby(ckeys)[sc].sum().sort_index();rr=r.set_index(ckeys).sort_index();assert q.index.equals(rr.index);same(q,rr[sc]);
    calc=np.array([corr_from(v) for v in q.to_numpy()]);np.testing.assert_allclose(calc,rr.pearson.to_numpy(),rtol=1e-8,atol=1e-9,equal_nan=True)
    assert r.pearson.dropna().abs().le(1+1e-10).all()
    # Imputation must be independent of probe test values.
    tr=np.array([[1.,np.nan,2.],[3.,5.,2.],[2.,7.,2.]]);te=np.array([[100.,np.nan,123.]])
    z1,_,m1,s1=transform(tr,te);z2,_,m2,s2=transform(tr,te*10000)
    same(z1,z2);same(m1,m2);same(s1,s2);same(m1,[2.,6.,2.]);assert np.isfinite(z1).all()
    mo=pd.read_csv(root/'temporal_month_metrics.csv'); sm=pd.read_csv(root/'temporal_month_samples.csv')
    check_reduction(p[(p.protocol=='temporal')&p.variant.isin(MAIN)],mo,keys)
    for side,number in [('train',f['n_train']),('test',f['n_test'])]:
        assert sm[sm.side==side].groupby('step').n_windows.sum().eq(number).all()
    tmo=mo[(mo.variant=='persistence')&(mo['index']=='NDVI')][['step','target_month','n']].sort_values(['step','target_month']).reset_index(drop=True)
    smo=sm[sm.side=='test'][['step','target_month','n_windows']].rename(columns={'n_windows':'n'}).sort_values(['step','target_month']).reset_index(drop=True)
    pd.testing.assert_frame_equal(tmo,smo,check_dtype=False)
    if reference is not None:
        rm=json.loads((reference/'summary.json').read_text(encoding='utf-8'))
        assert m['folds']==rm['folds'] and m['columns']==rm['columns'] and m['variants']==rm['variants']
        for path in sorted(root.glob('*.csv')):
            if path.name=='metrics_overall_primary.csv': continue
            pd.testing.assert_frame_equal(pd.read_csv(path),pd.read_csv(reference/path.name),check_dtype=False,check_exact=False,rtol=1e-7,atol=1e-9)
        print('OK: numerical replication against packaged reference CSVs')
    verify_causality()
    print('OK: split hashes, fold disjointness, counts, pooled and area reductions, lead/month reductions, persistence, correlation sufficient statistics, train-only transform')
    print('VALIDAZIONE A.5.2.3 COMPLETATA')

if __name__=='__main__':
    p=argparse.ArgumentParser(allow_abbrev=False);p.add_argument('--results',required=True,type=Path);p.add_argument('--reference',type=Path);a=p.parse_args();verify(a.results,a.reference)
