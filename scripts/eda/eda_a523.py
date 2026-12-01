"""A.5.2.3: fit-only weather information probes on the trusted course NPZ snapshot.
No external evaluation split, no future_noise, no future VI in features.
All transforms/coefficients of probes are fitted inside each probe training fold.
NumPy/pandas only; no changes to Foundation or DL models.
"""
import argparse
import hashlib
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from eda_a521 import (iter_areas, FEATURES, TARGETS, HOLD, CUTOFF, VAL_START,
                     EXPECTED_COUNTS, EXPECTED_HASH, EXPECTED_FIT_HASH)

NAMES = ['NDVI', 'GNDVI', 'EVI']
WEATHER = FEATURES[:8]
CLOUD = FEATURES[8:11]
COV = WEATHER + CLOUD
SEGMENTS = ['history_older', 'history_last5', 'future_prefix', 'future_last5']
H = [f'vi_{t}_{j}' for t in (1, 2, 3) for j in NAMES] + ['history_gap12', 'history_gap23', 'lead_days']
CAL = [f'{t}_{trig}{k}' for t in ('origin', 'target') for k in (1,2,3) for trig in ('sin','cos')]
COLS = H + CAL + [f'{s}_{kind}_{v}' for s in SEGMENTS for kind in ('mean','missing') for v in COV]
COL = {v: i for i,v in enumerate(COLS)}
RIDGE = 1e-3
T_CUTOFF = np.datetime64('2019-01-01')
T_START = np.datetime64('2019-01-08')

def indices(names):
    return np.array([COL[k] for k in names], dtype=int)

def block(segments, kind, variables):
    return [f'{s}_{kind}_{v}' for s in segments for v in variables]

HC = H + CAL
HCM = HC + block(SEGMENTS, 'missing', WEATHER)
W_H = block(SEGMENTS[:2], 'mean', WEATHER)
W_F = block(SEGMENTS[2:], 'mean', WEATHER)
W = HCM + W_H + W_F
FULL = W + block(SEGMENTS, 'mean', CLOUD) + block(SEGMENTS, 'missing', CLOUD)
VARIANTS = {'history':H, 'history_calendar':HC, 'history_calendar_masks':HCM,
            'weather_history':HCM+W_H, 'weather_future':HCM+W_F,
            'weather_both':W, 'weather_clouds':FULL}
for v in WEATHER:
    omit = set(block(SEGMENTS, 'mean', [v]))
    VARIANTS[f'drop_{v}'] = [c for c in W if c not in omit]
PRIMARY = ['persistence', 'history', 'history_calendar', 'history_calendar_masks',
        'weather_history', 'weather_future', 'weather_both', 'weather_clouds']
# Sensitivity added after inspecting the primary comparison; no parameter tuning.
HM = H + block(SEGMENTS, 'missing', WEATHER)
CAL1 = [f'{t}_{trig}1' for t in ('origin','target') for trig in ('sin','cos')]
SENSITIVITY = {
    'history_masks_no_calendar':HM,
    'weather_history_no_calendar':HM+W_H,
    'weather_future_no_calendar':HM+W_F,
    'weather_both_no_calendar':HM+W_H+W_F,
    'weather_clouds_no_calendar':HM+W_H+W_F+block(SEGMENTS,'mean',CLOUD)+block(SEGMENTS,'missing',CLOUD),
    'history_calendar_first_harmonic':H+CAL1,
    'history_calendar_target_only':H+[c for c in CAL if c.startswith('target_')],
}
VARIANTS.update(SENSITIVITY)
temp_cols=set(block(SEGMENTS,'mean',WEATHER[5:8]))
VARIANTS['drop_temperature_family']=[c for c in W if c not in temp_cols]
MAIN=PRIMARY+list(SENSITIVITY)

@lru_cache(maxsize=4096)
def calendar(d):
    d = np.datetime64(d, 'D')
    jan = d.astype('datetime64[Y]').astype('datetime64[D]')
    nxt = (d.astype('datetime64[Y]') + np.timedelta64(1, 'Y')).astype('datetime64[D]')
    phase = 2*np.pi*float((d-jan)/(nxt-jan))
    return np.array([x for k in (1,2,3) for x in (np.sin(k*phase), np.cos(k*phase))])

def summarize(x):
    valid = np.isfinite(x)
    n = valid.sum(axis=0)
    m = np.divide(np.where(valid,x,0.).sum(axis=0,dtype=np.float64),n,
                  out=np.full(x.shape[1],np.nan),where=n>0)
    return np.r_[m, 1-n/len(x)]

def window_features(history, future, hm, fm, hd, fd, td, pos):
    """Independent of targets and of future days after the particular horizon."""
    h = np.where(~hm & np.isfinite(history),history,np.nan)
    f = np.where(~fm[:,:11] & np.isfinite(future[:,:11]),future[:,:11],np.nan)
    v = h[:,18:21]
    clear = np.isfinite(v).all(axis=1)
    assert clear.sum() == 3 and clear[-1] and np.isfinite(v).any(axis=1).sum() == 3
    vi = v[clear]
    gaps = np.diff(hd[clear]).astype('timedelta64[D]').astype(int)
    lead = (td-hd[-1]).astype('timedelta64[D]').astype(int)
    assert len(h)>5 and np.all(gaps>0) and np.all(lead>=5)
    old = summarize(h[:-5,:11]); recent = summarize(h[-5:,:11]); origin = calendar(hd[-1])
    features = []
    for t,p,l in zip(td,pos,lead):
        prefix = f[:int(p)+1]
        assert len(prefix)==l and fd[p]==t
        features.append(np.r_[vi.ravel(),gaps,l,origin,calendar(t),old,recent,
                              summarize(prefix),summarize(prefix[-5:])])
    return np.asarray(features,dtype=np.float32), vi[-1].astype(np.float32), lead

def extract(src):
    xs=[]; last=[]; ys=[]; info=[]; leads=[]
    counts=Counter(); fp=hashlib.sha256(); fh=hashlib.sha256()
    for i_area,(area,npz,meta) in enumerate(iter_areas(src),1):
        assert meta['area']==area and meta['feature_names']==FEATURES and meta['target_names']==TARGETS
        with np.load(npz,allow_pickle=True) as z:
            h,f,hm,fm,hd,fd,td,t,tm,cl,po=(z[k] for k in ('history','future','history_mask','future_mask','history_timestamps','future_timestamps','target_timestamps','target','target_mask','climate','future_target_positions'))
        assert len(h)==len(meta['metadata_records'])
        for i,r in enumerate(meta['metadata_records']):
            hs,fs,ts=(np.asarray(a[i],dtype='datetime64[D]') for a in (hd,fd,td))
            part='val_s' if area in HOLD else 'fit' if max(ts[-1],fs[-1])<CUTOFF else 'val_t' if hs[0]>=VAL_START else 'excluded'
            counts[part]+=1; fp.update(f'{area}.npz:{i}:{part}\n'.encode())
            if part!='fit':continue
            fh.update(f'{area}.npz:{i}:fit\n'.encode())
            assert np.array_equal(fs[po[i]],ts) and fs[-1]==ts[-1]
            assert r['area']==area and r['climate']==str(cl[i])
            assert np.all(np.diff(hs).astype(int)==1) and np.all(np.diff(fs).astype(int)==1)
            assert fs[0]-hs[-1]==np.timedelta64(1,'D')
            x,baseline,l=window_features(np.asarray(h[i]),np.asarray(f[i]),np.asarray(hm[i],bool),np.asarray(fm[i],bool),hs,fs,ts,po[i])
            y=np.asarray(t[i],np.float64)
            assert y.shape==(3,3) and np.isfinite(y).all() and not np.asarray(tm[i],bool).any()
            xs.append(x); last.append(baseline); ys.append(y); leads.append(l)
            info.append((f'{area}.npz:{i}',area,r['csv'],str(cl[i]),str(hs[0]),str(fs[-1])))
        if i_area%20==0:print('Aree lette:',i_area,flush=True)
    assert dict(counts)==EXPECTED_COUNTS and fp.hexdigest()==EXPECTED_HASH and fh.hexdigest()==EXPECTED_FIT_HASH
    X=np.stack(xs); L=np.stack(last).astype(np.float64); Y=np.stack(ys); leads=np.stack(leads)
    meta=pd.DataFrame(info,columns=['id','area','source_csv','climate','start','end'])
    assert X.shape==(EXPECTED_COUNTS['fit'],3,len(COLS)) and len(meta)==len(np.unique(meta.id))
    assert np.isfinite(X[:,:,indices(HC)]).all() and np.isfinite(Y).all() and np.isfinite(L).all()
    assert np.array_equal(X[:,:,COL['lead_days']],leads)
    return X,L,Y,leads,meta,{'partition_counts':dict(counts),'split_sha256':fp.hexdigest(),'fit_ids_sha256':fh.hexdigest()}

def hash_ids(meta,sel):
    return hashlib.sha256(''.join(f'{v}\n' for v in meta.id[sel]).encode()).hexdigest()

def folds(meta):
    sizes=meta.groupby('area').size().sort_index().to_dict(); groups=[[],[],[]]; loads=[0,0,0]
    for a,n in sorted(sizes.items(),key=lambda z:(-z[1],z[0])):
        k=int(np.argmin(loads));groups[k].append(a);loads[k]+=n
    covered=np.zeros(len(meta),int)
    for k,g in enumerate(groups,1):
        te=meta.area.isin(g).to_numpy();tr=~te;covered+=te
        assert not set(meta.area[tr])&set(meta.area[te]);yield 'spatial',str(k),tr,te
    assert (covered==1).all()
    tr=meta.end.to_numpy(dtype='datetime64[D]')<T_CUTOFF
    te=meta.start.to_numpy(dtype='datetime64[D]')>=T_START
    assert not (tr&te).any() and tr.any() and te.any()
    assert meta.end[tr].max()<meta.start[te].min()
    yield 'temporal','1',tr,te

def transform(train,test):
    valid=np.isfinite(train); n=valid.sum(axis=0)
    mu=np.divide(np.where(valid,train,0).sum(axis=0),n,out=np.zeros(train.shape[1]),where=n>0)
    centered=np.where(valid,train-mu,0.)
    sd=np.sqrt(np.mean(centered**2,axis=0));sd=np.where(sd>1e-12,sd,1.)
    return centered/sd,np.where(np.isfinite(test),test-mu,0.)/sd,mu,sd

def predict(gram, cross, z_test, cols, ymean, lam):
    k=indices(cols); a=gram[np.ix_(k,k)].copy();a.flat[::len(k)+1]+=lam
    beta=np.linalg.solve(a,cross[k]);return z_test[:,k]@beta+ymean

def correlation_stats(x,y):
    mask=np.isfinite(x)&np.isfinite(y);x=x[mask].astype(np.float64);y=y[mask].astype(np.float64)
    return np.array([len(x),x.sum(),y.sum(),x@x,y@y,x@y],dtype=np.float64)

def corr_from(s):
    n,sx,sy,sxx,syy,sxy=s
    if n<2:return np.nan
    dx=max(0.,sxx-sx*sx/n);dy=max(0.,syy-sy*sy/n)
    return (sxy-sx*sy/n)/np.sqrt(dx*dy) if dx>0 and dy>0 else np.nan

def run_probes(X,L,Y,leads,meta):
    metric=[];area_metric=[];by_lead=[];assoc=[];manifest=[];by_month=[];sample_month=[]
    area_array=meta.area.to_numpy()
    for protocol,fold,tr,te in folds(meta):
        train_areas=sorted(set(area_array[tr]));test_areas=sorted(set(area_array[te]));
        manifest.append(dict(protocol=protocol,fold=fold,n_train=int(tr.sum()),n_test=int(te.sum()),n_excluded=int((~(tr|te)).sum()),train_areas=train_areas,test_areas=test_areas,shared_areas=len(set(train_areas)&set(test_areas)),train_end=meta.end[tr].max(),test_start=meta.start[te].min(),train_sha256=hash_ids(meta,tr),test_sha256=hash_ids(meta,te)))
        print(protocol,fold,'train/test:',int(tr.sum()),int(te.sum()),flush=True)
        ate=area_array[te];aind=np.searchsorted(test_areas,ate); an=np.bincount(aind,minlength=len(test_areas))
        for s in range(3):
            rawtr=X[tr,s].astype(np.float64);rawte=X[te,s].astype(np.float64)
            ztr,zte,mu,sd=transform(rawtr,rawte)
            R=Y[:,s]-L;rtr=R[tr];rte=R[te];rmean=rtr.mean(axis=0)
            gram=ztr.T@ztr;cross=ztr.T@(rtr-rmean);lam=RIDGE*tr.sum()
            predictions={'persistence':np.zeros_like(rte)}
            for name,cols in VARIANTS.items():predictions[name]=predict(gram,cross,zte,cols,rmean,lam)
            lte=leads[te,s]
            # Target dates are known benchmark positions, reconstructed from start + gaps + lead.
            dates=meta.start.to_numpy(dtype='datetime64[D]')+(X[:,s,COL['history_gap12']]+X[:,s,COL['history_gap23']]+leads[:,s]).astype('timedelta64[D]')
            month=dates.astype('datetime64[M]').astype(str);mte=month[te]
            if protocol=='temporal':
                for side,sel in [('train',tr),('test',te)]:
                    for mo in sorted(set(month[sel])):
                        mm=sel&(month==mo)
                        sample_month.append((side,s+1,mo,int(mm.sum()),len(set(area_array[mm])),*R[mm].mean(axis=0)))
            for name,p in predictions.items():
                assert np.isfinite(p).all()
                err=rte-p;ab=np.abs(err);sq=err**2
                for j,index in enumerate(NAMES):
                    metric.append((protocol,fold,s+1,index,name,len(err),ab[:,j].sum(),sq[:,j].sum(),err[:,j].sum()))
                    if name in MAIN:
                        sums=[np.bincount(aind,weights=v[:,j],minlength=len(test_areas)) for v in (ab,sq,err)]
                        for k,area in enumerate(test_areas):area_metric.append((protocol,fold,area,s+1,index,name,int(an[k]),*(v[k] for v in sums)))
                        for low,high in [(0,5),(5,10),(10,15),(15,20),(20,30),(30,70)]:
                            m=(lte>low)&(lte<=high)
                            if m.any():by_lead.append((protocol,fold,s+1,index,name,f'{low+1}-{high}',int(m.sum()),ab[m,j].sum(),sq[m,j].sum(),err[m,j].sum()))
                        if protocol=='temporal':
                            for mo in sorted(set(mte)):
                                m=mte==mo;by_month.append((protocol,fold,s+1,index,name,mo,int(m.sum()),ab[m,j].sum(),sq[m,j].sum(),err[m,j].sum()))
            # Residualize the weather means against history/calendar/weather masks on train.
            # Observed means only contribute to held-out correlations.
            kb=indices(HCM);kw=indices(W_H+W_F);a=gram[np.ix_(kb,kb)].copy();a.flat[::len(kb)+1]+=lam
            weatherhat=zte[:,kb]@np.linalg.solve(a,gram[np.ix_(kb,kw)])
            yres=rte-predictions['history_calendar_masks']
            for k,ci in enumerate(kw):
                obs=np.isfinite(rawte[:,ci]);raw=rawte[:,ci]
                xres=np.where(obs,zte[:,ci]-weatherhat[:,k],np.nan)
                for j,index in enumerate(NAMES):
                    for kind,x,y in [('raw',raw,rte[:,j]),('adjusted',xres,yres[:,j])]:
                        q=correlation_stats(x,y);assoc.append((protocol,fold,s+1,index,COLS[ci],kind,*q))
        print('  completato',flush=True)
    mcols=['protocol','fold','step','index','variant','n','sum_abs','sum_sq','sum_error']
    a_cols=['protocol','fold','area','step','index','variant','n','sum_abs','sum_sq','sum_error']
    lcols=['protocol','fold','step','index','variant','lead_bin','n','sum_abs','sum_sq','sum_error']
    ccols=['protocol','fold','step','index','feature','kind','n','sx','sy','sxx','syy','sxy']
    monthcols=['protocol','fold','step','index','variant','target_month','n','sum_abs','sum_sq','sum_error']
    samplecols=['side','step','target_month','n_windows','n_areas','mean_residual_NDVI','mean_residual_GNDVI','mean_residual_EVI']
    return pd.DataFrame(metric,columns=mcols),pd.DataFrame(area_metric,columns=a_cols),pd.DataFrame(by_lead,columns=lcols),pd.DataFrame(assoc,columns=ccols),manifest,pd.DataFrame(by_month,columns=monthcols),pd.DataFrame(sample_month,columns=samplecols)

def metrics(d,keys):
    q=d.groupby(keys,sort=False,observed=True)[['n','sum_abs','sum_sq','sum_error']].sum().reset_index()
    q['mae']=q.sum_abs/q.n;q['rmse']=np.sqrt(q.sum_sq/q.n);q['bias_y_minus_pred']=q.sum_error/q.n
    return q

def verify_causality():
    h=np.ones((11,21),np.float32);hm=np.zeros_like(h,bool);h[:,18:]=np.nan;h[[0,5,10],18:]=.4;hm[:,18:]=~np.isfinite(h[:,18:])
    f=np.ones((15,21),np.float32);fm=np.zeros_like(f,bool);f[:,18:]=np.nan;fm[:,18:]=True
    hd=np.arange('2019-01-01','2019-01-12',dtype='datetime64[D]');fd=np.arange('2019-01-12','2019-01-27',dtype='datetime64[D]');pos=np.array([4,9,14]);td=fd[pos]
    x,_,_=window_features(h,f,hm,fm,hd,fd,td,pos)
    f[5:,:11]=1000.;f[:,18:]=12345.;fm[:,18:]=False
    x2,_,_=window_features(h,f,hm,fm,hd,fd,td,pos)
    np.testing.assert_array_equal(x[0],x2[0]);assert not np.array_equal(x[1],x2[1])
    print('OK: feature del primo target indipendenti da giorni successivi e VI future',flush=True)

def main(src,out):
    verify_causality();X,L,Y,leads,meta,m=extract(src)
    a,b,c,d,fold_info,mo,sm=run_probes(X,L,Y,leads,meta)
    p=metrics(a,['protocol','step','index','variant'])
    overall=metrics(a,['protocol','variant']);byarea=metrics(b,['protocol','area','step','index','variant'])
    area_macro=byarea.groupby(['protocol','step','index','variant']).agg(n_areas=('area','nunique'),mae_macro_area=('mae','mean'),rmse_macro_area=('rmse','mean')).reset_index()
    l=metrics(c,['protocol','lead_bin','index','variant'])
    r=d.groupby(['protocol','step','index','feature','kind'],sort=False)[['n','sx','sy','sxx','syy','sxy']].sum().reset_index()
    r['pearson']=[corr_from(q) for q in r[['n','sx','sy','sxx','syy','sxy']].to_numpy()]
    for fn,df in [('metrics_by_fold',metrics(a,['protocol','fold','step','index','variant'])),('metrics_by_step',p),('metrics_overall',overall),('metrics_by_area',byarea),('macro_area',area_macro),('metrics_by_lead',l),('correlation_stats_by_fold',d),('weather_correlations',r),('temporal_month_metrics',metrics(mo,['protocol','target_month','step','index','variant'])),('temporal_month_samples',sm)]:
        df.to_csv(out/(fn+'.csv'),index=False)
    m.update({'scope':'fit only: no feature/target analysis in val_s, val_t, excluded or ID/OOD','source':str(src),'n_fit_windows':len(meta),'n_features_total':len(COLS),'variants':{k:len(v) for k,v in VARIANTS.items()},'columns':COLS,'primary_variants':PRIMARY,'sensitivity_variants':list(SENSITIVITY)+['drop_temperature_family'],'folds':fold_info,'temporal_cutoff':str(T_CUTOFF),'temporal_start':str(T_START),'ridge_alpha_per_training_row':RIDGE,'weather_segments':SEGMENTS,'versions':{'numpy':np.__version__,'pandas':pd.__version__},'note':'Point diagnostics only; separate regression per horizon with 3 simultaneous independent linear outputs; no tuning. Residual y-last in raw scale. Spatial folds use all times, temporal test only later dates. Weather forecast truncated at each target inclusive. No climate ID, location or source CSV as predictor. All coefficients and imputation estimated in probe training folds.'})
    (out/'summary.json').write_text(json.dumps(m,indent=2,allow_nan=False),encoding='utf-8')
    print('\nMAE complessivo (raw; tre indici e tre orizzonti pooled):')
    print(overall[overall.variant.isin(MAIN)].pivot(index='variant',columns='protocol',values='mae').reindex(MAIN).round(6).to_string())
    print('\nMAE per step e indice:')
    print(p[p.variant.isin(['persistence','history_calendar_masks','weather_both','weather_clouds'])].pivot(index=['protocol','step','index'],columns='variant',values='mae').round(6).to_string())

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False);p.add_argument('--data',required=True,type=Path);p.add_argument('--out',required=True,type=Path);args=p.parse_args();args.out.mkdir(parents=True,exist_ok=False);main(args.data,args.out)
