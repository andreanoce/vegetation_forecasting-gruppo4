"""Check exported A.5.2.5 evidence and prior fold identity; optional replication."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from eda_a525 import test,eligible,BLOCKS,MIN_WINDOWS,MIN_AREAS,MIN_CSV
from eda_a523 import folds,hash_ids,metrics
from eda_a521 import EXPECTED_HASH,EXPECTED_FIT_HASH

VALUES=['n','sum_abs','sum_sq','sum_error','mae','rmse']

def compare(a,b,keys,values=VALUES):
    a=a.sort_values(keys).reset_index(drop=True);b=b.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(a[keys],b[keys],check_dtype=False)
    np.testing.assert_allclose(a[values].to_numpy(float),b[values].to_numpy(float),rtol=2e-7,atol=2e-10,equal_nan=True)


def verify(root,reference,previous):
    read=lambda name:pd.read_csv(root/name)
    m=json.loads((root/'summary.json').read_text());prev=json.loads((previous/'a523_summary.json').read_text())
    assert m['split_sha256']==EXPECTED_HASH and m['fit_ids_sha256']==EXPECTED_FIT_HASH and m['n_fit']==81476
    assert (m['min_windows'],m['min_areas'],m['min_csv_groups'])==(MIN_WINDOWS,MIN_AREAS,MIN_CSV)
    w=read('windows.csv.gz');assert len(w)==81476 and w.id.is_unique
    assert len(m['folds'])==4 and len(prev['folds'])==4
    f=read('fold_climate_support.csv');d=read('probe_strata.csv');d['fold']=d.fold.astype(str);f['fold']=f.fold.astype(str)
    assert set(d.block)==set(BLOCKS) and set(d.variant)=={'general','conditioned','specialist','persistence'}
    assert np.isfinite(d[['sum_abs','sum_sq','sum_error']]).all().all() and (d.n>0).all()
    for (p,k,tr,te),a,b in zip(folds(w),m['folds'],prev['folds']):
        for key in ('protocol','fold','n_train','n_test','n_excluded','train_sha256','test_sha256','train_areas','test_areas','train_end','test_start'):assert a[key]==b[key],key
        assert a['train_sha256']==hash_ids(w,tr) and a['test_sha256']==hash_ids(w,te)
        q=eligible(w[tr]);allowed=sorted(q.loc[q.eligible,'climate']);assert a['eligible_climates']==allowed
        sup=w.climate[te].isin(allowed);assert a['n_supported_test']==int(sup.sum())
        y=f[(f.protocol==p)&(f.fold==k)].set_index('climate');assert sorted(y.index[y.eligible])==allowed
        for side,sel in [('train',tr),('test',te)]:
            c=w[sel].climate.value_counts();np.testing.assert_array_equal(y[f'n_windows_{side}'].fillna(0).sort_index(),c.reindex(y.index,fill_value=0).sort_index())
        s=d[(d.protocol==p)&(d.fold==k)]
        counts=s.groupby(['block','variant','step','index']).n.sum();assert (counts==te.sum()).all()
        assert (s.supported==s.climate.isin(allowed)).all()
        st=s.groupby(['block','variant','step','index','area','climate','supported']).n.sum().reset_index()
        expected=w[te].groupby(['area','climate']).size().rename('n').reset_index()
        for block in BLOCKS:
            for variant in ('general','conditioned','specialist','persistence'):
                for step in (1,2,3):
                    for index in ('NDVI','GNDVI','EVI'):
                        z=st[(st.block==block)&(st.variant==variant)&(st.step==step)&(st['index']==index)]
                        compare(z,expected,['area','climate'],['n'])
        # Unsupported classes must give exactly the same predictions (checked in runtime),
        # hence also identical exported sufficient statistics.
        z=s[~s.supported];keys=['block','step','index','area','climate']
        for v in ('conditioned','specialist'):
            compare(z[z.variant==v],z[z.variant=='general'],keys,['n','sum_abs','sum_sq','sum_error'])
    old=read('fit_climate_support.csv');c=pd.read_csv(previous/'a521_climate_counts.csv').set_index('climate')
    np.testing.assert_array_equal(old.set_index('climate').loc[c.index,'n_windows'],c.fit)
    np.testing.assert_array_equal(w.climate.value_counts().sort_index(),c.fit.sort_index());assert old.n_windows.sum()==81476
    for scope,sub in [('all',d),('supported',d[d.supported])]:
        for name,keys in [('overall',['protocol','block','variant']),('climate',['protocol','block','variant','climate']),('step',['protocol','block','variant','step','index']),('area',['protocol','block','variant','area'])]:
            t=read(f'probe_{scope}_{name}.csv');compare(metrics(sub,keys),t,keys)
            if name in ('area','climate'):
                a=t.groupby(keys[:-1]).agg(n_groups=(keys[-1],'nunique'),mae_macro=('mae','mean'),rmse_macro=('rmse','mean')).reset_index();compare(a,read(f'probe_{scope}_macro_{name}.csv'),keys[:-1],['n_groups','mae_macro','rmse_macro'])
    o=read('probe_all_overall.csv');keys=['protocol','variant'];ref=pd.read_csv(previous/'a523_metrics_overall.csv')
    for block,base in [('history','history'),('weather_future','weather_future_no_calendar')]:
        q=o[(o.block==block)&o.variant.isin(['general','persistence'])].copy();q['variant']=q.variant.replace({'general':base});compare(q,ref[ref.variant.isin([base,'persistence'])],keys)
    p=read('fit_persistence_by_group.csv');q=read('fit_climate_persistence.csv');s=p[p.group=='climate'];assert s.n.sum()==81476*9 and p[p.group=='area'].n.sum()==81476*9
    agg=s.groupby('key')[['n','sum_abs','sum_sq']].sum().reset_index();agg['mae']=agg.sum_abs/agg.n;agg['rmse']=np.sqrt(agg.sum_sq/agg.n);compare(agg,q,['key'],['n','sum_abs','sum_sq','mae','rmse'])
    leads=read('fit_persistence_by_climate_lead.csv');assert leads.n.sum()==81476*9;g=leads.groupby(['climate','step','index'])[['n','sum_abs','sum_sq']].sum().reset_index();compare(g,s.rename(columns={'key':'climate'}),['climate','step','index'],['n','sum_abs','sum_sq'])
    v=read('fit_variance_decomposition.csv');assert len(v)==54 and v.between_fraction.between(0,1).all()
    test()
    if reference:
        for rf in sorted(reference.glob('*.csv')):
            pd.testing.assert_frame_equal(pd.read_csv(rf),read(rf.name),check_exact=False,rtol=2e-7,atol=2e-10,check_dtype=False)
        pd.testing.assert_frame_equal(w,pd.read_csv(reference/'windows.csv.gz'),check_dtype=False)
        print('OK: numerical replication against reference CSVs and window inventory')
    print('OK: split hashes, identical diagnostic folds, class support, exact fallback, paired counts, pooled/macro reductions, prior EDA probes, variance shares')
    print('VALIDAZIONE A.5.2.5 COMPLETATA')

if __name__=='__main__':
    p=argparse.ArgumentParser(allow_abbrev=False);p.add_argument('--results',required=True,type=Path);p.add_argument('--reference',type=Path);p.add_argument('--previous',type=Path,default=Path(__file__).parent/'reference');args=p.parse_args();verify(args.results,args.reference,args.previous)
