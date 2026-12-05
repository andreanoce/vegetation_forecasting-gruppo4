"""Verify A.5.2.6 exports, prior reference and optional numerical replication."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from eda_a526 import (POINT,PROB,STATS,MIN_CAL,LEAD_LABELS,lead_bin,reserve,metrics,bootstrap,tests)
from eda_a523 import folds,hash_ids,NAMES
from eda_a521 import EXPECTED_HASH,EXPECTED_FIT_HASH


def compare(a,b,keys,cols=None):
    a=a.sort_values(keys).reset_index(drop=True);b=b.sort_values(keys).reset_index(drop=True)
    if cols is None:
        pd.testing.assert_frame_equal(a,b,check_dtype=False,check_exact=False,rtol=3e-7,atol=2e-10)
    else:
        pd.testing.assert_frame_equal(a[keys],b[keys],check_dtype=False)
        np.testing.assert_allclose(a[cols],b[cols],rtol=3e-7,atol=2e-10,equal_nan=True)


def verify(root,reference,previous):
    read=lambda name:pd.read_csv(root/name,dtype={'fold':str})
    m=json.loads((root/'summary.json').read_text());prev=json.loads((previous/'a523_summary.json').read_text())
    assert m['split_sha256']==EXPECTED_HASH and m['fit_ids_sha256']==EXPECTED_FIT_HASH
    w=read('windows.csv.gz');assert len(w)==81476 and w.id.is_unique
    d=read('strata.csv.gz');b=read('quantile_bank.csv');t=read('trend_coefficients.csv')
    assert set(d.variant)==set(POINT+PROB) and set(d[d.kind=='point'].variant)==set(POINT)
    assert set(d[d.kind=='prob'].variant)==set(PROB)
    assert (d.n>0).all() and np.isfinite(d[STATS[:6]]).all().all()
    point=d[d.kind=='point'];prob=d[d.kind=='prob'];assert point[STATS[6:]].isna().all().all()
    assert np.isfinite(prob[STATS]).all().all() and (prob.crossing==0).all()
    assert np.allclose(prob.covered+prob.below+prob.above,prob.n)
    for k in ('covered','below','above','le10','le50','le90'):
        assert prob[k].between(0,prob.n).all()
    assert ((prob.le10<=prob.le50)&(prob.le50<=prob.le90)).all()
    assert np.allclose(prob.sum_pb50,prob.sum_abs/2) and (prob.sum_width>=0).all()
    assert t.alpha.between(0,1).all() and len(t)==36
    assert len(b)==4*3*3*7*7 and np.isfinite(b[['q10','q50','q90','base_q10','base_q50','base_q90']]).all().all()
    assert ((b.q10<=b.q50)&(b.q50<=b.q90)).all()
    assert (b.local_quantile==(b.conditional & (b.n_group>=MIN_CAL))).all()
    np.testing.assert_array_equal(b.loc[~b.local_quantile,['q10','q50','q90']],b.loc[~b.local_quantile,['base_q10','base_q50','base_q90']])
    assert len(m['folds'])==4 and len(prev['folds'])==4
    for (p,k,tr,te),mf,pf in zip(folds(w),m['folds'],prev['folds']):
        for key in ('protocol','fold','n_train','n_test','n_excluded','train_sha256','test_sha256','train_areas','test_areas','train_end','test_start'):assert mf[key]==pf[key],key
        ft,ca=reserve(w,tr)
        assert not (ft&ca).any() and not (ft&te).any() and not (ca&te).any()
        assert not set(w.area[ft]) & set(w.area[ca])
        for label,sel in [('fit',ft),('cal',ca),('test',te)]:
            assert mf[f'n_{label}']==int(sel.sum()) and mf[f'{label}_sha256']==hash_ids(w,sel)
            assert mf[f'{label}_areas']==sorted(set(w.area[sel]))
        sub=d[(d.protocol==p)&(d.fold==k)]
        bank=b[(b.protocol==p)&(b.fold==k)]
        for s in range(1,4):
            x=w[te][['area','climate',f'lead_{s}']].copy();x['lead_bin']=np.array(LEAD_LABELS)[lead_bin(x[f'lead_{s}'])]
            expected=x.groupby(['area','climate','lead_bin']).size().rename('n').reset_index()
            for v in POINT+PROB:
                for j in NAMES:
                    z=sub[(sub.variant==v)&(sub.step==s)&(sub['index']==j)]
                    compare(z,expected,['area','climate','lead_bin'],['n'])
            for v in PROB:
                sel=ft if v=='persistence_empirical_fit' else ca
                counts=np.bincount(lead_bin(w.loc[sel,f'lead_{s}']),minlength=7)
                nt=np.bincount(lead_bin(w.loc[te,f'lead_{s}']),minlength=7)
                for j in NAMES:
                    a=bank[(bank.variant==v)&(bank.step==s)&(bank['index']==j)].set_index('lead_bin').loc[LEAD_LABELS]
                    np.testing.assert_array_equal(a.n_group,counts);np.testing.assert_array_equal(a.n_test_group,nt)
                    assert (a.n_source==sel.sum()).all()
                    assert (a.source==('fit' if sel is ft else 'cal')).all()
    keys=['protocol','kind','variant']
    for name,group in [('overall',keys),('by_step',keys+['step','index']),('by_area',keys+['area']),('by_climate',keys+['climate']),('by_lead',keys+['lead_bin','index']),('by_fold',keys+['fold'])]:
        compare(metrics(d,group),read(f'metrics_{name}.csv'),group)
    a=read('metrics_by_area.csv');q=a.groupby(keys,sort=True).agg(n_areas=('area','nunique'),mae_macro_area=('mae','mean'),rmse_macro_area=('rmse','mean'),crps_macro_area=('crps_quantile_approx','mean'),picp_macro_area=('picp','mean')).reset_index()
    compare(q,read('metrics_macro_area.csv'),keys)
    compare(bootstrap(d),read('paired_area_bootstrap.csv'),['protocol','kind','reference','variant','metric'])
    o=read('metrics_overall.csv');ref=pd.read_csv(previous/'a523_metrics_overall.csv')
    vals=['n','sum_abs','sum_sq','mae','rmse'];g=['protocol','variant']
    compare(o[o.variant=='persistence'],ref[ref.variant=='persistence'],g,vals)
    f=read('full_fold_reference.csv');f.variant=f.variant.replace({'ridge_history':'history','ridge_weather_future':'weather_future_no_calendar'})
    compare(f,ref[ref.variant.isin(f.variant.unique())],g,vals)
    tests()
    if reference:
        for rf in sorted(reference.glob('*.csv')):
            pd.testing.assert_frame_equal(pd.read_csv(rf,dtype={'fold':str}),read(rf.name),check_dtype=False,check_exact=False,rtol=3e-7,atol=2e-10)
        pd.testing.assert_frame_equal(w,pd.read_csv(reference/'windows.csv.gz'),check_dtype=False)
        pd.testing.assert_frame_equal(d,pd.read_csv(reference/'strata.csv.gz',dtype={'fold':str}),check_dtype=False,check_exact=False,rtol=3e-7,atol=2e-10)
        print('OK: numerical replication against reference CSVs and inventory')
    print('OK: split hashes, identical diagnostic folds, disjoint fit/calibration, matched counts, ordered quantiles, fallback, sufficient statistics, macro/pooled, prior probes, paired bootstrap')
    print('VALIDAZIONE A.5.2.6 COMPLETATA')

if __name__=='__main__':
    p=argparse.ArgumentParser(allow_abbrev=False);p.add_argument('--results',required=True,type=Path);p.add_argument('--reference',type=Path);p.add_argument('--previous',type=Path,default=Path(__file__).parent/'reference');a=p.parse_args();verify(a.results,a.reference,a.previous)
