import argparse, hashlib, json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from eda_a521 import (iter_areas, FEATURES, TARGETS, HOLD, CUTOFF, VAL_START,
    EXPECTED_COUNTS, EXPECTED_HASH, EXPECTED_FIT_HASH)
from eda_a523 import (NAMES, WEATHER, H, COLS, COL, W_H, W_F, SEGMENTS,
    RIDGE, folds, hash_ids, transform, window_features, metrics, block)

# Blocchi di feature per studiare separatamente gap storici, maschere di missingness e lunghezze dei run mancanti.
GAPS=['history_gap12','history_gap23']
BASE=[c for c in H if c not in GAPS]
HM=block(SEGMENTS[:2],'missing',WEATHER);FM=block(SEGMENTS[2:],'missing',WEATHER)

# Statistiche di continuità dei missing per ciascuna delle 8 variabili meteo: run più lungo, run finale, tutto mancante.
RH=[f'history_{k}_{w}' for k in ('longest','trailing','never') for w in WEATHER]
RF=[f'future_{k}_{w}' for k in ('longest','trailing','never') for w in WEATHER]

# Elenco completo delle feature.
ALL=COLS+RH+RF;CI={v:i for i,v in enumerate(ALL)}

# Varianti dei probe Ridge: con/senza gap, maschere history/future, run-length e valori meteo.
VARIANTS={'history_no_gaps':BASE,'history_gaps':H,'history_hmask':H+HM,
 'history_fmask':H+FM,'history_masks':H+HM+FM,'history_masks_runs':H+HM+FM+RH+RF,
 'weather_no_masks':H+W_H+W_F,'weather_hmask':H+W_H+W_F+HM,
 'weather_fmask':H+W_H+W_F+FM,'weather_masks':H+W_H+W_F+HM+FM,
 'weather_masks_runs':H+W_H+W_F+HM+FM+RH+RF}
# Tutti conservano il lead time del target. No calendario, no ID geografici/climatici.

def runs(m):
    """Lunghezze delle sequenze di valori mancanti."""
    # Dato un array booleano (T x C, True = mancante), calcola per ogni colonna:
    # - longest: lunghezza massima di un blocco consecutivo di missing.
    # - trailing: lunghezza del blocco di missing all'ultimo giorno.
    # - never: indicatore (0/1) che la variabile è mancante per l'intero segmento.
    m=np.asarray(m,bool);idx=np.arange(len(m))[:,None]
    ages=idx-np.maximum.accumulate(np.where(~m,idx,-1),axis=0)
    return np.r_[ages.max(axis=0),ages[-1],m.all(axis=0)].astype(np.float32)


def features(h,f,hm,fm,hd,fd,td,pos):
    """Feature della finestra con le statistiche sui mancanti."""
    # Estende le feature causali di eda_a523 con le statistiche di run-length meteo
    # (costanti sui 3 orizzonti per history; troncate al giorno target pos[s] incluso per future).
    x,last,lead=window_features(h,f,hm,fm,hd,fd,td,pos)
    return np.c_[x,np.tile(runs(hm[:,:8]),(3,1)),np.stack([runs(fm[:p+1,:8]) for p in pos])],last,lead


def verify_features():
    """Test delle feature su una finestra sintetica."""
    # Test sintetico su casi noti: verifica causalità dei prefissi futuri, esclusione VI future e correttezza di runs().
    h=np.ones((11,21),np.float32);h[:,18:]=np.nan;h[[0,5,10],18:]=.4
    f=np.ones((15,21),np.float32);f[:,18:]=np.nan;h[2:5,1]=np.nan;f[4:8,1]=np.nan
    hm=~np.isfinite(h);fm=~np.isfinite(f)
    hd=np.arange('2019-01-01','2019-01-12',dtype='datetime64[D]');fd=np.arange('2019-01-12','2019-01-27',dtype='datetime64[D]');pos=np.array([4,9,14]);td=fd[pos]
    a,_,_=features(h,f,hm,fm,hd,fd,td,pos)
    f[5:,:11]=1000.;fm[5:,:11]=False;f[:,18:]=12345.;fm[:,18:]=False
    b,_,_=features(h,f,hm,fm,hd,fd,td,pos)
    np.testing.assert_array_equal(a[0],b[0]);assert not np.array_equal(a[1],b[1])
    np.testing.assert_array_equal(runs([[1,0],[1,1],[0,1],[1,0]]),[2,2,1,0,0,0]);np.testing.assert_array_equal(runs(np.ones((4,2),bool)),[4,4,4,4,1,1])
    print('OK: run lengths, causal prefixes, future VI excluded',flush=True)


def extract(src,out):
    """Estrae feature e statistiche sui mancanti dal train."""
    # Estrae le feature estese del fit e calcola in parallelo tutte le statistiche di missingness meteo:
    # pattern a 8 bit (256 stati), co-occorrenze Jaccard, segmentazioni per clima/mese/area e metadati finestra.
    X=[];L=[];Y=[];rows=[];counts=Counter();fp=hashlib.sha256();fh=hashlib.sha256()
    patterns=defaultdict(lambda:np.zeros(256,np.int64)); segments=defaultdict(lambda:np.zeros((2,8),np.int64))
    ws=defaultdict(lambda:np.zeros((7,8),np.int64));checks=Counter()
    for i_area,(area,npz,meta) in enumerate(iter_areas(src),1):
        assert meta['area']==area and meta['feature_names']==FEATURES and meta['target_names']==TARGETS
        with np.load(npz,allow_pickle=True) as z:
            h,f,hm,fm,hd,fd,td,t,tm,cl,po=(z[k] for k in ('history','future','history_mask','future_mask','history_timestamps','future_timestamps','target_timestamps','target','target_mask','climate','future_target_positions'))
        assert len(h)==len(meta['metadata_records'])
        for i,r in enumerate(meta['metadata_records']):
            hs,fs,ts=(np.asarray(a[i],dtype='datetime64[D]') for a in (hd,fd,td))
            part='val_s' if area in HOLD else 'fit' if max(ts[-1],fs[-1])<CUTOFF else 'val_t' if hs[0]>=VAL_START else 'excluded'
            counts[part]+=1;fp.update(f'{area}.npz:{i}:{part}\n'.encode())
            if part!='fit':continue
            fh.update(f'{area}.npz:{i}:fit\n'.encode());hv,fv=np.asarray(h[i]),np.asarray(f[i]);hm0,fm0=np.asarray(hm[i],bool),np.asarray(fm[i],bool)
            # Verifica corrispondenza esatta tra maschere booleane e NaN, assenza di VI future e continuità giornaliera.
            assert np.array_equal(hm0,~np.isfinite(hv)) and np.array_equal(fm0,~np.isfinite(fv))
            assert np.all(fm0[:,18:]) and np.array_equal(fs[po[i]],ts) and fs[-1]==ts[-1]
            assert r['area']==area and r['climate']==str(cl[i]);assert np.all(np.diff(hs).astype(int)==1) and np.all(np.diff(fs).astype(int)==1) and fs[0]-hs[-1]==np.timedelta64(1,'D')
            climate=str(cl[i]);month=int(str(hs[-1])[5:7]);x,last,lead=features(hv,fv,hm0,fm0,hs,fs,ts,po[i])
            y=np.asarray(t[i],np.float64);assert y.shape==(3,3) and np.isfinite(y).all() and not np.asarray(tm[i],bool).any()
            # Verifica che i due gap tra le 3 acquisizioni clear-sky coprano esattamente l'intera durata di history.
            g1,g2=x[0,[COL['history_gap12'],COL['history_gap23']]].astype(int);assert g1+g2+1==len(hv)
            checks['windows_3_synchronous_clear']+=1;checks['windows_last_clear_at_origin']+=1
            row={'id':f'{area}.npz:{i}','area':area,'source_csv':r['csv'],'climate':climate,'start':str(hs[0]),'end':str(fs[-1]),'origin_month':month,'gap12':g1,'gap23':g2,'history_days':len(hv),'future_days':len(fv)}
            # Accumula statistiche di missingness meteo (colonne 0..7) separatamente per history e future.
            for side,m in [('history',hm0[:,:8]),('future',fm0[:,:8])]:
                n=len(m);ms=m.sum(axis=0);run=runs(m)[:8].astype(int)
                # Codifica ogni riga di 8 bit di missingness in un intero 0..255 e ne conta le occorrenze.
                patterns[side]+=np.bincount(m.astype(np.int64)@(1<<np.arange(8)),minlength=256)
                for key in [(side,'climate',climate),(side,'origin_month',str(month)),(side,'area',area)]:
                    segments[key][0]+=n;segments[key][1]+=ms
                # Accumula i 7 contatori per variabile: giorni, missing, any, all, run>=5, run>=10, primo giorno mancante.
                ws[side]+=np.stack([np.full(8,n),ms,ms>0,ms==n,run>=5,run>=10,m[0]])
                row[f'{side}_missing_frac']=float(m.mean());row[f'{side}_any_missing']=bool(m.any());row[f'{side}_max_run']=int(run.max())
                # Conta le celle mancanti che precedono la prima osservazione disponibile (per future solo se assente in tutta history).
                before=np.cumsum(~m,axis=0)==0
                if side=='future':before &= hm0[:,:8].all(axis=0)
                checks[f'{side}_missing_before_first_observed_cells']+=int((before&m).sum())
            # Registra per ciascuno dei 3 orizzonti il lead time e la missingness nel rispettivo prefisso futuro.
            for s,p in enumerate(po[i],1):
                m=fm0[:p+1,:8];row[f'h{s}_lead']=int(lead[s-1]);row[f'h{s}_future_any_missing']=bool(m.any());row[f'h{s}_future_max_run']=int(runs(m)[:8].max())
            X.append(x);L.append(last);Y.append(y);rows.append(row)
        if i_area%20==0:print('Aree lette:',i_area,flush=True)
    # Verifica finale di conteggi, hash dello split e unicità degli ID.
    assert dict(counts)==EXPECTED_COUNTS and fp.hexdigest()==EXPECTED_HASH and fh.hexdigest()==EXPECTED_FIT_HASH
    X=np.stack(X);L=np.stack(L).astype(np.float64);Y=np.stack(Y);meta=pd.DataFrame(rows);n=len(meta);assert n==EXPECTED_COUNTS['fit'] and meta.id.is_unique
    # Costruzione delle 4 tabelle riassuntive di missingness: sintesi, pattern, co-occorrenza Jaccard e segmenti.
    summary=[];pat=[];seg=[];co=[]
    for side,vs in ws.items():
        for j,name in enumerate(WEATHER):
            nd,miss,anywin,allwin,r5,r10,first=map(int,vs[:,j]);summary.append(dict(side=side,variable=name,n_days=nd,n_missing=miss,missing_rate=miss/nd,n_windows=n,windows_any_missing=anywin,windows_all_missing=allwin,windows_run_ge5=r5,windows_run_ge10=r10,windows_first_missing=first))
        p=patterns[side];bits=((np.arange(256)[:,None]>>np.arange(8))&1).astype(int);assert np.array_equal(p@bits,vs[1]) and int(p.sum())==int(vs[0,0])
        for k in np.flatnonzero(p):pat.append(dict(side=side,pattern=int(k),missing_variables='|'.join(np.array(WEATHER)[bits[k].astype(bool)]) or 'none',n_days=int(p[k]),share=float(p[k]/p.sum())))
        # Matrice 8x8 di co-occorrenza dei missing tra coppie di variabili meteo e indice di Jaccard.
        joint=bits.T@(p[:,None]*bits)
        for j,v in enumerate(WEATHER):
            for k,w in enumerate(WEATHER):
                na,nb,ab=map(int,(joint[j,j],joint[k,k],joint[j,k]));den=na+nb-ab;co.append(dict(side=side,var1=v,var2=w,n_both=ab,n_union=den,jaccard=ab/den if den else np.nan))
    for (side,group,key),v in segments.items():
        for j,name in enumerate(WEATHER):seg.append(dict(side=side,group=group,key=key,variable=name,n_days=int(v[0,j]),n_missing=int(v[1,j]),missing_rate=float(v[1,j]/v[0,j])))
    for name,data in [('weather_missingness',summary),('mask_patterns',pat),('mask_cooccurrence',co),('missingness_segments',seg)]:pd.DataFrame(data).to_csv(out/(name+'.csv'),index=False)
    # Discretizza i gap storici e la severità della missingness storica in classi e salva windows.csv.gz.
    meta['max_history_gap']=meta[['gap12','gap23']].max(axis=1);meta['gap_bin']=pd.cut(meta.max_history_gap,[0,5,10,15,np.inf],labels=['5','6-10','11-15','16+']).astype(str)
    meta['history_missing_bin']=np.where(~meta.history_any_missing,'none',np.where(meta.history_max_run>=5,'run_ge5','run_1_4'))
    meta.to_csv(out/'windows.csv.gz',index=False,compression='gzip')
    manifest={'scope':'fit only','partition_counts':dict(counts),'split_sha256':fp.hexdigest(),'fit_ids_sha256':fh.hexdigest(),'n_fit_windows':n,'checks':dict(checks),'n_areas':meta.area.nunique(),'source':str(src),'variants':VARIANTS,'ridge_alpha_per_training_row':RIDGE,'weighting':'window-day exposure; overlapping rows retained; not independent samples','note':'Future weather mask/values available only up to the relevant requested target; lead days known in all variants. No calendar or geographic identifiers in probes; diagnostic not final independent assessment.'}
    return X,L,Y,meta,manifest


def descriptive(L,Y,meta,out):
    """Tabelle descrittive su gap e mancanti."""
    # Analisi descrittiva dei gap storici e delle prestazioni della persistenza stratificate
    # per gap_bin, history_missing_bin, future_missing_bin (con e senza fascia di lead time).
    pd.concat([meta.gap12,meta.gap23],ignore_index=True).value_counts().sort_index().rename_axis('gap_days').reset_index(name='n_gaps').to_csv(out/'history_gap_counts.csv',index=False)
    meta.groupby(['gap12','gap23']).size().reset_index(name='n_windows').to_csv(out/'history_gap_joint.csv',index=False)
    parts=[]
    for s in range(3):
        t=meta[['area','climate','gap_bin','history_missing_bin']].copy();t['step']=s+1;t['lead_bin']=pd.cut(meta[f'h{s+1}_lead'],[0,5,10,15,20,30,np.inf],labels=['1-5','6-10','11-15','16-20','21-30','31+']).astype(str)
        t['future_missing_bin']=np.where(~meta[f'h{s+1}_future_any_missing'],'none',np.where(meta[f'h{s+1}_future_max_run']>=5,'run_ge5','run_1_4'))
        for j,index in enumerate(NAMES):
            q=t.copy();e=Y[:,s,j]-L[:,j];q['index']=index;q['n']=1;q['sum_abs']=abs(e);q['sum_sq']=e**2;q['sum_error']=e;parts.append(q)
    df=pd.concat(parts,ignore_index=True)
    for var in ['gap_bin','history_missing_bin','future_missing_bin']:
        metrics(df,['step','index',var,'lead_bin']).to_csv(out/f'persistence_by_{var}_lead.csv',index=False);metrics(df,['step','index',var]).to_csv(out/f'persistence_by_{var}.csv',index=False)


def probes(X,L,Y,meta,out):
    """Esegue le sonde Ridge sui fold."""
    # Esegue i probe Ridge sui 3 fold spaziali + 1 temporale (importati da eda_a523) sul residuo Y - ultima_VI
    # e salva le metriche per fold, complessive, per step, per area, macro-area e per strato.
    rows=[];ar=[];st=[];manifest=[]
    for protocol,fold,tr,te in folds(meta):
        manifest.append(dict(protocol=protocol,fold=fold,n_train=int(tr.sum()),n_test=int(te.sum()),n_excluded=int((~(tr|te)).sum()),train_sha256=hash_ids(meta,tr),test_sha256=hash_ids(meta,te),train_areas=sorted(set(meta.area[tr])),test_areas=sorted(set(meta.area[te])),train_end=meta.end[tr].max(),test_start=meta.start[te].min()))
        print(protocol,fold,int(tr.sum()),int(te.sum()),flush=True);names,ai=np.unique(meta.area[te],return_inverse=True);an=np.bincount(ai)
        labs={g:meta[g][te].to_numpy() for g in ('gap_bin','history_missing_bin')}
        for s in range(3):
            # Standardizzazione solo sul training fold; Gram e cross-prodotto normalizzati per n_train (equivalente a lam = RIDGE * n_train).
            ztr,zte,_,_=transform(X[tr,s].astype(np.float64),X[te,s].astype(np.float64));r=Y[:,s]-L;rt=r[tr];rtest=r[te];mu=rt.mean(axis=0);gram=ztr.T@ztr/len(rt);cross=ztr.T@(rt-mu)/len(rt)
            for variant,cols in [('persistence',[])]+list(VARIANTS.items()):
                if cols:
                    # Risolve il sistema Ridge (Gram + RIDGE*I) beta = cross sulla sottomatrice delle colonne della variante.
                    k=np.array([CI[c] for c in cols]);a=gram[np.ix_(k,k)].copy();a.flat[::len(k)+1]+=RIDGE;e=rtest-(zte[:,k]@np.linalg.solve(a,cross[k])+mu)
                else:e=rtest
                assert np.isfinite(e).all()
                # Accumula somme sufficienti di errore globali, per area e per strato (gap_bin, history_missing_bin).
                for j,index in enumerate(NAMES):
                    v=e[:,j];base=(protocol,fold,s+1,index,variant);rows.append((*base,len(v),abs(v).sum(),v@v,v.sum()));aa=np.bincount(ai,weights=abs(v));ss=np.bincount(ai,weights=v*v);bb=np.bincount(ai,weights=v)
                    ar.extend((*base,a,int(n),x,y,z) for a,n,x,y,z in zip(names,an,aa,ss,bb))
                    for group,labels in labs.items():
                        for b in sorted(set(labels)):
                            vals=v[labels==b];st.append((*base,group,b,len(vals),abs(vals).sum(),vals@vals,vals.sum()))
    # Aggregazione e salvataggio di tutti i CSV dei probe.
    base=['protocol','fold','step','index','variant'];sums=['n','sum_abs','sum_sq','sum_error'];df=pd.DataFrame(rows,columns=base+sums);a=pd.DataFrame(ar,columns=base+['area']+sums);st=pd.DataFrame(st,columns=base+['group','bin']+sums)
    metrics(df,base).to_csv(out/'probe_by_fold.csv',index=False);overall=metrics(df,['protocol','variant']);overall.to_csv(out/'probe_overall.csv',index=False);metrics(df,['protocol','variant','step','index']).to_csv(out/'probe_by_step.csv',index=False)
    a=metrics(a,['protocol','variant','area']);a.to_csv(out/'probe_by_area.csv',index=False);a.groupby(['protocol','variant']).agg(n_areas=('area','nunique'),mae_macro_area=('mae','mean'),rmse_macro_area=('rmse','mean')).reset_index().to_csv(out/'probe_macro_area.csv',index=False)
    metrics(st,['protocol','variant','step','index','group','bin']).to_csv(out/'probe_by_stratum.csv',index=False)
    print(overall.pivot(index='variant',columns='protocol',values='mae').round(6).to_string(),flush=True);return manifest


def main(src,out):
    """Esegue l'analisi e salva i risultati."""
    # Pipeline principale: test sintetico -> estrazione e audit missingness -> analisi descrittiva -> probe Ridge -> summary.json.
    verify_features();X,L,Y,meta,m=extract(src,out);descriptive(L,Y,meta,out);m['folds']=probes(X,L,Y,meta,out)
    (out/'summary.json').write_text(json.dumps(m,indent=2,allow_nan=False),encoding='utf-8');print(pd.read_csv(out/'weather_missingness.csv').to_string(index=False));print(pd.read_csv(out/'history_gap_counts.csv').to_string(index=False))

if __name__=='__main__':
    # Entrypoint CLI: richiede --data (cartella o zip del train) e --out (nuova cartella di output).
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False);p.add_argument('--data',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);main(a.data,a.out)