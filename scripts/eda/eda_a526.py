"""A.5.2.6. Baseline puntuali e probabilistiche sul fit originale.
Riusa esattamente i fold A.5.2.3. Riserva aree del train di ogni fold
per quantili residui, mai test diagnostici o split ufficiali.
Solo NumPy/pandas; nessuna modifica al repository del progetto.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from eda_a523 import (extract, folds, hash_ids, transform, indices, H, HM, W_F,
                      COL, NAMES, RIDGE, verify_causality)

Q = np.array([.1, .5, .9])
LEAD_BOUNDS = np.array([5,10,15,20,25,30])
LEAD_LABELS = ['01-05','06-10','11-15','16-20','21-25','26-30','31+']
CAL_FRAC = .20
CAL_SEED = 42
MIN_CAL = 200
BLOCKS = {'ridge_history':H, 'ridge_weather_future':HM+W_F}
POINT = ['persistence','history_mean','linear_trend','damped_trend', *BLOCKS]
PROB = ['persistence_empirical_fit','persistence_empirical_cal','persistence_lead_cal',
        'ridge_history_cal','ridge_history_lead_cal',
        'ridge_weather_future_cal','ridge_weather_future_lead_cal']
STATS = ['n','sum_abs','sum_sq','sum_error','sum_target_abs','sum_persistence_abs',
         'sum_pb10','sum_pb50','sum_pb90','covered','sum_width','below','above','le10','le50','le90','crossing']


def reserve(meta,tr):
    areas=sorted(set(meta.area[tr]),key=lambda a:(hashlib.sha256(f'a526/cal/{CAL_SEED}/{a}'.encode()).hexdigest(),a))
    n=max(1,int(np.ceil(CAL_FRAC*len(areas))))
    assert n<len(areas)
    ca=tr & meta.area.isin(areas[:n]).to_numpy();ft=tr & ~ca
    assert not (ft&ca).any() and np.array_equal(ft|ca,tr)
    assert not set(meta.area[ft]) & set(meta.area[ca])
    return ft,ca


def ridge_fit_predict(xtr,rtr,*xs):
    """Same standardized Ridge objective as A.5.2.3, alpha=N*RIDGE."""
    ztr,_,mu,sd=transform(xtr,xtr[:1]);mean=rtr.mean(axis=0)
    gram=ztr.T@ztr
    gram.flat[::gram.shape[0]+1]+=len(xtr)*RIDGE
    beta=np.linalg.solve(gram,ztr.T@(rtr-mean))
    return [(np.where(np.isfinite(x),x-mu,0.)/sd)@beta+mean for x in xs]


def trend(X,leads):
    """Time-aware OLS slope on three observed acquisitions; anchor to last VI."""
    h=X[:,0,:9].astype(float).reshape(-1,3,3)
    a=X[:,0,COL['history_gap12']].astype(float)
    b=X[:,0,COL['history_gap23']].astype(float)
    t=np.stack([-a-b,-b,np.zeros(len(a))],axis=1)
    t-=t.mean(axis=1,keepdims=True)
    slope=(t[:,:,None]*h).sum(axis=1)/(t*t).sum(axis=1)[:,None]
    return slope[:,None,:]*leads[:,:,None]


def lead_bin(days):
    return np.searchsorted(LEAD_BOUNDS,days,side='left')


def qbank(errors,lb,conditional):
    """Errors y - point forecast; output offsets indexed by lead bin, index, q.
    Fall back to the unconditional per-step quantiles if support < MIN_CAL.
    """
    assert errors.ndim==2 and errors.shape[1]==3 and np.isfinite(errors).all()
    base=np.quantile(errors,Q,axis=0).T
    bins=np.repeat(base[None,:,:],len(LEAD_LABELS),axis=0)
    counts=np.bincount(lb,minlength=len(LEAD_LABELS))
    ok=(counts>=MIN_CAL)&conditional
    for k in np.flatnonzero(ok): bins[k]=np.quantile(errors[lb==k],Q,axis=0).T
    assert np.isfinite(bins).all() and (np.diff(bins,axis=-1)>=0).all()
    assert np.array_equal(bins[~ok],np.broadcast_to(base,bins[~ok].shape))
    return base,bins,counts,ok


def metrics(d,keys):
    q=d.groupby(keys,sort=True,observed=True)[STATS].sum(min_count=1).reset_index()
    q['mae']=q.sum_abs/q.n;q['rmse']=np.sqrt(q.sum_sq/q.n)
    q['bias_y_minus_pred']=q.sum_error/q.n
    q['wmape']=q.sum_abs/q.sum_target_abs.replace(0,np.nan)
    q['relmae_persistence']=q.sum_abs/q.sum_persistence_abs.replace(0,np.nan)
    q['pinball_loss']=(q.sum_pb10+q.sum_pb50+q.sum_pb90)/(3*q.n)
    q['crps_quantile_approx']=2*q.pinball_loss
    q['picp']=q.covered/q.n;q['mpiw']=q.sum_width/q.n
    q['below_q10']=q.below/q.n;q['above_q90']=q.above/q.n
    q['coverage_q10']=q.le10/q.n;q['coverage_q50']=q.le50/q.n;q['coverage_q90']=q.le90/q.n
    q['quantile_crossing_rate']=q.crossing/q.n
    q['coverage_error']=(q.picp-.8).abs()
    q['quantile_calibration_error']=((q.coverage_q10-.1).abs()+(q.coverage_q50-.5).abs()+(q.coverage_q90-.9).abs())/3
    return q


def record(protocol,fold,s,variant,kind,yp,y,L,group_codes,groups):
    assert yp.shape==(*y.shape,3) and np.isfinite(yp).all()
    e=y-yp[:,:,1];ep=y-L
    d=y[:,:,None]-yp
    pb=np.maximum(Q*d,(Q-1)*d)
    covered=(y>=yp[:,:,0])&(y<=yp[:,:,2]);cross=(np.diff(yp,axis=-1)<0).any(axis=-1)
    assert not cross.any()
    n=np.bincount(group_codes,minlength=len(groups))
    rows=[]
    for j,index in enumerate(NAMES):
        a=[np.abs(e[:,j]),e[:,j]**2,e[:,j],np.abs(y[:,j]),np.abs(ep[:,j])]
        if kind=='prob':
            a.extend([pb[:,j,0],pb[:,j,1],pb[:,j,2],covered[:,j],yp[:,j,2]-yp[:,j,0],y[:,j]<yp[:,j,0],y[:,j]>yp[:,j,2],y[:,j]<=yp[:,j,0],y[:,j]<=yp[:,j,1],y[:,j]<=yp[:,j,2],cross[:,j]])
        sums=[np.bincount(group_codes,weights=v,minlength=len(groups)) for v in a]
        if kind!='prob':sums.extend([np.full(len(groups),np.nan)]*(len(STATS)-1-len(sums)))
        for k,(area,cl,b) in enumerate(groups):
            rows.append((protocol,fold,s+1,index,variant,kind,area,cl,LEAD_LABELS[b],n[k],*(v[k] for v in sums)))
    return rows


def point_q(p):return np.repeat(p[:,:,None],3,axis=-1)


def run(X,L,Y,leads,meta):
    trd=trend(X,leads);r=Y-L[:,None,:];area=meta.area.to_numpy();cl=meta.climate.to_numpy()
    lb=lead_bin(leads)
    manifest=[];rows=[];banks=[];full=[];damps=[]
    for protocol,fold,tr,te in folds(meta):
        ft,ca=reserve(meta,tr)
        assert not (ft&te).any() and not (ca&te).any()
        if protocol=='spatial':assert not set(area[tr]) & set(area[te])
        else: assert meta.end[tr].max()<meta.start[te].min()
        a=dict(protocol=protocol,fold=fold,n_train=int(tr.sum()),n_test=int(te.sum()),n_excluded=int((~(tr|te)).sum()),train_sha256=hash_ids(meta,tr),test_sha256=hash_ids(meta,te),train_areas=sorted(set(area[tr])),test_areas=sorted(set(area[te])),train_end=meta.end[tr].max(),test_start=meta.start[te].min())
        for label,sel in [('fit',ft),('cal',ca)]:
            a.update({f'n_{label}':int(sel.sum()),f'{label}_sha256':hash_ids(meta,sel),f'{label}_areas':sorted(set(area[sel])),f'{label}_start':meta.start[sel].min(),f'{label}_end':meta.end[sel].max()})
        manifest.append(a)
        print(protocol,fold,'fit/cal/test:',int(ft.sum()),int(ca.sum()),int(te.sum()),flush=True)
        for s in range(3):
            key=pd.MultiIndex.from_arrays([area[te],cl[te],lb[te,s]])
            codes,groups=key.factorize(sort=True)
            denom=np.sum(trd[ft,s]**2,axis=0)
            alpha=np.clip(np.divide(np.sum(trd[ft,s]*r[ft,s],axis=0),denom,out=np.zeros(3),where=denom>0),0,1)
            for j,index in enumerate(NAMES):damps.append((protocol,fold,s+1,index,alpha[j]))
            ptest={'persistence':L[te], 'history_mean':X[te,0,:9].reshape(-1,3,3).astype(float).mean(axis=1),
                   'linear_trend':L[te]+trd[te,s], 'damped_trend':L[te]+trd[te,s]*alpha}
            pcal={'persistence':L[ca]}
            for name,cols in BLOCKS.items():
                k=indices(cols);xf=X[:,s,k].astype(float)
                predcal,predtest=ridge_fit_predict(xf[ft],r[ft,s],xf[ca],xf[te])
                pcal[name]=L[ca]+predcal;ptest[name]=L[te]+predtest
                # Independent check of previously published full-fold regression.
                [p]=ridge_fit_predict(xf[tr],r[tr,s],xf[te]);e=r[te,s]-p
                for j,index in enumerate(NAMES):full.append((protocol,fold,s+1,index,name,len(e),abs(e[:,j]).sum(),np.sum(e[:,j]**2)))
            for name,p in ptest.items():rows.extend(record(protocol,fold,s,name,'point',point_q(p),Y[te,s],L[te],codes,groups))
            for name,parent,sel,conditional in [
                    ('persistence_empirical_fit','persistence',ft,False),
                    ('persistence_empirical_cal','persistence',ca,False),
                    ('persistence_lead_cal','persistence',ca,True),
                    ('ridge_history_cal','ridge_history',ca,False),
                    ('ridge_history_lead_cal','ridge_history',ca,True),
                    ('ridge_weather_future_cal','ridge_weather_future',ca,False),
                    ('ridge_weather_future_lead_cal','ridge_weather_future',ca,True)]:
                residual=Y[sel,s]-(L[sel] if parent=='persistence' else pcal[parent])
                base,bank,counts,ok=qbank(residual,lb[sel,s],conditional)
                q=ptest[parent][:,:,None]+bank[lb[te,s]]
                rows.extend(record(protocol,fold,s,name,'prob',q,Y[te,s],L[te],codes,groups))
                for j,index in enumerate(NAMES):
                    for b,label in enumerate(LEAD_LABELS):
                        banks.append((protocol,fold,s+1,index,name,'fit' if sel is ft else 'cal',bool(conditional),label,int(counts[b]),int(sel.sum()),bool(ok[b]),int(np.sum(lb[te,s]==b)),*base[j],*bank[b,j]))
    return (pd.DataFrame(rows,columns=['protocol','fold','step','index','variant','kind','area','climate','lead_bin',*STATS]),
            manifest,pd.DataFrame(banks,columns=['protocol','fold','step','index','variant','source','conditional','lead_bin','n_group','n_source','local_quantile','n_test_group','base_q10','base_q50','base_q90','q10','q50','q90']),
            pd.DataFrame(full,columns=['protocol','fold','step','index','variant','n','sum_abs','sum_sq']),
            pd.DataFrame(damps,columns=['protocol','fold','step','index','alpha']))


def summaries(d,out):
    common=['protocol','kind','variant']
    for name,keys in [('overall',common),('by_step',common+['step','index']),('by_lead',common+['lead_bin','index']),('by_area',common+['area']),('by_climate',common+['climate']),('by_fold',common+['fold'])]:
        t=metrics(d,keys);t.to_csv(out/f'metrics_{name}.csv',index=False)
        if name=='by_area':
            m=t.groupby(common,sort=True).agg(n_areas=('area','nunique'),mae_macro_area=('mae','mean'),rmse_macro_area=('rmse','mean'),crps_macro_area=('crps_quantile_approx','mean'),picp_macro_area=('picp','mean')).reset_index();m.to_csv(out/'metrics_macro_area.csv',index=False)


def bootstrap(d):
    """Paired area cluster bootstrap of fixed out-of-sample predictions.
    Not uncertainty across retrainings; assumes resampled areas as exchangeable units.
    """
    a=metrics(d,['protocol','kind','variant','area']);pairs=[('point','persistence','ridge_history','mae'),('point','persistence','ridge_weather_future','mae'),('point','ridge_history','ridge_weather_future','mae'),('prob','persistence_empirical_cal','persistence_lead_cal','crps_quantile_approx'),('prob','persistence_empirical_cal','ridge_history_cal','crps_quantile_approx'),('prob','persistence_empirical_cal','ridge_weather_future_cal','crps_quantile_approx'),('prob','persistence_empirical_cal','ridge_weather_future_lead_cal','crps_quantile_approx')]
    rows=[];rng=np.random.default_rng(42)
    for protocol in sorted(a.protocol.unique()):
        sub=a[a.protocol==protocol];n_areas=sub.area.nunique();draw=rng.integers(0,n_areas,size=(2000,n_areas))
        for kind,b,m,col in pairs:
            x=sub[(sub.kind==kind)&(sub.variant==b)].sort_values('area');y=sub[(sub.kind==kind)&(sub.variant==m)].sort_values('area')
            assert np.array_equal(x.area,y.area) and np.array_equal(x.n,y.n)
            n=x.n.to_numpy();bx=x[col].to_numpy();my=y[col].to_numpy()
            diff=(bx-my)*n;den=bx*n
            est=100*diff.sum()/den.sum();boot=100*diff[draw].sum(axis=1)/den[draw].sum(axis=1)
            lo,hi=np.quantile(boot,[.025,.975])
            rows.append((protocol,kind,b,m,col,n_areas,int((my<bx).sum()),est,lo,hi))
    return pd.DataFrame(rows,columns=['protocol','kind','reference','variant','metric','n_areas','areas_improved','relative_improvement_pct','bootstrap_p025','bootstrap_p975'])


def tests():
    verify_causality()
    e=np.tile(np.arange(201,dtype=float)[:,None],(1,3));b=np.r_[np.zeros(200,int),1]
    base,bank,n,ok=qbank(e,b,True)
    assert n[:2].tolist()==[200,1] and ok.sum()==1 and ok[0]
    np.testing.assert_array_equal(bank[1],base)
    np.testing.assert_allclose(bank[0,:,1],99.5)
    assert lead_bin(np.array([5,10,30,31])).tolist()==[0,1,5,6]
    x=np.arange(20,dtype=float).reshape(10,2);r=x[:,:1]*.03
    a,=ridge_fit_predict(x,r,x)
    assert np.isfinite(a).all()
    y=np.array([0.,.5,1.]);p=np.array([[.2,.3,.4],[.2,.3,.4],[.2,.3,.4]])
    d=y[:,None]-p;pb=np.maximum(Q*d,(Q-1)*d)
    interval=p[:,2]-p[:,0]+10*np.maximum(p[:,0]-y,0)+10*np.maximum(y-p[:,2],0)
    np.testing.assert_allclose(2*pb.mean(axis=-1),(.5*abs(y-p[:,1])+.1*interval)/1.5)
    print('OK: causal features, quantile bank/fallback, Ridge, WIS identity',flush=True)


def main(src,out):
    tests();X,L,Y,leads,meta,m=extract(src)
    for s in range(3):meta[f'lead_{s+1}']=leads[:,s]
    meta.to_csv(out/'windows.csv.gz',index=False,compression='gzip')
    d,manifest,banks,full,damps=run(X,L,Y,leads,meta)
    d.to_csv(out/'strata.csv.gz',index=False,compression='gzip');banks.to_csv(out/'quantile_bank.csv',index=False);damps.to_csv(out/'trend_coefficients.csv',index=False)
    q=full.groupby(['protocol','variant'])[['n','sum_abs','sum_sq']].sum().reset_index();q['mae']=q.sum_abs/q.n;q['rmse']=np.sqrt(q.sum_sq/q.n);q.to_csv(out/'full_fold_reference.csv',index=False)
    summaries(d,out);bootstrap(d).to_csv(out/'paired_area_bootstrap.csv',index=False)
    m.update(scope='fit only; no official eval; subfit and calibration areas disjoint within each diagnostic training fold',folds=manifest,cal_fraction_areas=CAL_FRAC,cal_seed=CAL_SEED,min_cal_windows_per_step_lead_bin=MIN_CAL,quantiles=Q.tolist(),lead_bins=LEAD_LABELS,ridge_alpha_per_training_row=RIDGE,point_variants=POINT,prob_variants=PROB,weather_features=BLOCKS['ridge_weather_future'],bootstrap='2000 paired area resamples of fixed predictions, descriptive, conditional on folds/fitted models',note='Empirical residual quantiles, not conformal coverage guarantees. Quantile fitting on subfit for persistence_empirical_fit; all *_cal on reserved areas. All point models fitted on subfit, except full_fold_reference (comparability check only).')
    (out/'summary.json').write_text(json.dumps(m,indent=2,allow_nan=False),encoding='utf-8')
    result=pd.read_csv(out/'metrics_overall.csv')
    print(result[['protocol','kind','variant','mae','rmse','crps_quantile_approx','picp','mpiw','below_q10','above_q90']].round(6).to_string(index=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False);p.add_argument('--data',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);main(a.data,a.out)
