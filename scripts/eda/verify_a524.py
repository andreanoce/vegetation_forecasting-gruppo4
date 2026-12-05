"""Independent checks of A.5.2.4 exports; optional numerical comparison."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from eda_a524 import verify_features, VARIANTS, WEATHER, EXPECTED_HASH, EXPECTED_FIT_HASH
from eda_a523 import metrics

def compare(a,b,cols,values):
    a=a.sort_values(cols).reset_index(drop=True);b=b.sort_values(cols).reset_index(drop=True)
    pd.testing.assert_frame_equal(a[cols],b[cols],check_dtype=False)
    np.testing.assert_allclose(a[values].to_numpy(float),b[values].to_numpy(float),rtol=2e-7,atol=2e-10,equal_nan=True)

def verify(root,reference,previous):
    m=json.loads((root/'summary.json').read_text());prev=json.loads((previous/'summary.json').read_text())
    assert m['split_sha256']==EXPECTED_HASH and m['fit_ids_sha256']==EXPECTED_FIT_HASH
    assert m['n_fit_windows']==81476 and m['checks']['windows_3_synchronous_clear']==81476 and m['checks']['windows_last_clear_at_origin']==81476
    for a,b in zip(m['folds'],prev['folds']):
        for k in ('protocol','fold','n_train','n_test','n_excluded','train_sha256','test_sha256','train_areas','test_areas','train_end','test_start'):assert a[k]==b[k],k
        if a['protocol']=='spatial':assert not set(a['train_areas'])&set(a['test_areas'])
        else:assert a['train_end']<a['test_start']
    assert len(m['folds'])==4
    w=pd.read_csv(root/'windows.csv.gz');assert len(w)==81476 and w.id.is_unique
    assert ((w.gap12+w.gap23+1)==w.history_days).all()
    assert (w[['gap12','gap23']]>0).all().all()
    assert np.array_equal(w.h3_lead,w.future_days)
    g=pd.read_csv(root/'history_gap_counts.csv');assert g.n_gaps.sum()==2*len(w)
    p=pd.read_csv(root/'mask_patterns.csv');q=pd.read_csv(root/'weather_missingness.csv')
    for side in ('history','future'):
        s=p[p.side==side];v=q[q.side==side].set_index('variable').loc[WEATHER]
        b=((s.pattern.to_numpy()[:,None]>>np.arange(8))&1)
        assert s.n_days.sum()==w[f'{side}_days'].sum()
        np.testing.assert_array_equal(s.n_days.to_numpy()@b,v.n_missing)
        assert (v.windows_all_missing<=v.windows_any_missing).all() and (v.windows_run_ge10<=v.windows_run_ge5).all()
        assert (v.windows_run_ge5<=v.windows_any_missing).all()
        np.testing.assert_allclose(v.n_missing/v.n_days,v.missing_rate)
    old_profile=pd.read_csv(Path(__file__).parent/'reference_a521'/'distribution.csv')
    old_profile=old_profile[(old_profile.part=='fit') & (old_profile.variable.isin(WEATHER))].copy()
    old_profile['n_days']=old_profile.n;old_profile['n_missing']=old_profile.n-old_profile.valid
    compare(q,old_profile,['side','variable'],['n_days','n_missing'])
    o=pd.read_csv(root/'probe_overall.csv');f=pd.read_csv(root/'probe_by_fold.csv');a=pd.read_csv(root/'probe_by_area.csv');s=pd.read_csv(root/'probe_by_stratum.csv');keys=['protocol','variant'];values=['n','sum_abs','sum_sq','sum_error','mae','rmse']
    for source in (f,a,s[s.group=='gap_bin'],s[s.group=='history_missing_bin']):compare(metrics(source,keys),o,keys,values)
    assert set(o.variant)=={'persistence',*VARIANTS};assert (o[o.protocol=='spatial'].n==81476*9).all() and (o[o.protocol=='temporal'].n==20961*9).all()
    old=pd.read_csv(previous/'metrics_overall.csv');mapping={'persistence':'persistence','history_gaps':'history','history_masks':'history_masks_no_calendar','weather_masks':'weather_both_no_calendar'}
    check=o[o.variant.isin(mapping)].copy();check['variant']=check.variant.map(mapping);compare(check,old[old.variant.isin(mapping.values())],keys,values)
    for group in ('gap_bin','history_missing_bin','future_missing_bin'):
        t=pd.read_csv(root/f'persistence_by_{group}.csv');assert t.n.sum()==81476*9
        p0=metrics(t,['step','index']);p1=pd.read_csv(root/'probe_by_step.csv').query("protocol=='spatial' and variant=='persistence'");compare(p0,p1,['step','index'],values)
    verify_features()
    if reference:
        for rf in sorted(reference.glob('*.csv')):
            x=pd.read_csv(rf);y=pd.read_csv(root/rf.name);pd.testing.assert_frame_equal(x,y,check_exact=False,rtol=2e-7,atol=2e-10,check_dtype=False)
        pd.testing.assert_frame_equal(w,pd.read_csv(reference/'windows.csv.gz'),check_exact=False,rtol=2e-7,atol=2e-10,check_dtype=False)
        print('OK: numerical replication against reference CSVs and window inventory')
    print('OK: split hashes, identical diagnostic folds, gap counts, pattern marginals, pooled/area/stratum reductions, A.5.2.1 masks, A.5.2.3 shared probes, causal prefixes')
    print('VALIDAZIONE A.5.2.4 COMPLETATA')
if __name__=='__main__':
    p=argparse.ArgumentParser(allow_abbrev=False);p.add_argument('--results',required=True,type=Path);p.add_argument('--reference',type=Path);p.add_argument('--previous',type=Path,default=Path(__file__).parent/'reference_a523');args=p.parse_args();verify(args.results,args.reference,args.previous)
