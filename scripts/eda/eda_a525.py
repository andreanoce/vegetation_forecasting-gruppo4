import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from eda_a523 import (extract, folds, hash_ids, transform, metrics, indices, H, HM, W_F,
                      COL, NAMES, RIDGE, verify_causality)

# Soglie operative prefissate (non sottoposte a tuning) per considerare un clima eleggibile sul fold di train.
MIN_WINDOWS=500
MIN_AREAS=3
MIN_CSV=100
# Classi climatiche Köppen candidate per i modelli condizionati e specialisti.
CLASSES=['BSk','Cfa','Cfb','Csa','Csb','Dfa','Dfb','Dfc']
# I due blocchi di feature confrontati nei probe: solo storia VI/gap/lead oppure storia + maschere + meteo futuro.
BLOCKS={'history':H,'weather_future':HM+W_F}

def count_groups(m):
    """Numero di coppie (area, CSV) distinte."""
    # Conta il numero di serie sorgente (area, source_csv) distinte nel DataFrame `m`.
    return len(m[['area','source_csv']].drop_duplicates())


def climate_support(meta):
    """Supporto di finestre, aree e CSV per clima."""
    # Calcola per ogni classe climatica il supporto statistico: numero di finestre, aree, CSV,
    # quota dell'area dominante e numero effettivo di aree.
    records=[]
    for c,m in meta.groupby('climate',sort=True):
        a=m.area.value_counts();w=a/len(m)
        records.append(dict(climate=c,n_windows=len(m),n_areas=len(a),n_csv=count_groups(m),
                            top_area=a.index[0],top_area_share=float(w.iloc[0]),effective_areas=float(1/(w@w))))
    return pd.DataFrame(records)


def eligible(train):
    """Climi con supporto sufficiente."""
    # Determina quali climi soddisfano tutti i criteri di supporto usando esclusivamente il fold di training.
    q=climate_support(train)
    q['eligible']=q.climate.isin(CLASSES)&(q.n_windows>=MIN_WINDOWS)&(q.n_areas>=MIN_AREAS)&(q.n_csv>=MIN_CSV)
    return q


def ridge(train_x,train_y,test_x):
    """Ridge standardizzata: addestra e predice."""
    # Regressione Ridge multivariata con centratura di X e Y sul train e penalità RIDGE normalizzata per n_train.
    mu=train_x.mean(axis=0); ym=train_y.mean(axis=0); z=train_x-mu
    g=z.T@z/len(z);g.flat[::len(g)+1]+=RIDGE
    return (test_x-mu)@np.linalg.solve(g,z.T@(train_y-ym)/len(z))+ym


def climate_predict(ztr,zte,rtr,ctr,cte,allowed):
    """Predizioni generali, condizionate e specialistiche per clima."""
    # ztr e zte usano gia' la stessa identica trasformazione stimata solo sul fold per tutte le varianti.
    # 1) Modello generale addestrato su tutto il fold di training senza informazione climatica.
    general=ridge(ztr,rtr,zte)
    # Maschera delle finestre di test appartenenti a climi eleggibili sul train.
    supported=np.isin(cte,allowed)
    # Inizializza conditioned e specialist con il modello generale (fallback esatto per i climi non supportati).
    conditioned=general.copy();specialist=general.copy()
    if allowed:
        # 2) Modello condizionato: aggiunge indicatori one-hot per ciascun clima eleggibile.
        htr=(ctr[:,None]==np.array(allowed)[None,:]).astype(float)
        hte=(cte[:,None]==np.array(allowed)[None,:]).astype(float)
        if supported.any():
            conditioned[supported]=ridge(np.c_[ztr,htr],rtr,np.c_[zte[supported],hte[supported]])
        # 3) Modelli specialisti: un Ridge indipendente addestrato e valutato sui soli campioni di ogni clima eleggibile.
        for c in allowed:
            tr=ctr==c;te=cte==c
            if te.any():specialist[te]=ridge(ztr[tr],rtr[tr],zte[te])
    # Verifica rigorosa che sui climi non supportati le predizioni coincidano bit-per-bit con il modello generale.
    np.testing.assert_array_equal(conditioned[~supported],general[~supported])
    np.testing.assert_array_equal(specialist[~supported],general[~supported])
    return {'general':general,'conditioned':conditioned,'specialist':specialist},supported


def test():
    """Test su dati sintetici."""
    # Test sintetici rapidi prima di leggere i dati: causalità, fallback su clima sconosciuto e soglia MIN_AREAS.
    verify_causality()
    x=np.arange(20,dtype=float).reshape(10,2);r=x[:,:1]*.03
    cl=np.array(['Csa']*5+['Cfb']*5)
    pred,m=climate_predict(x,x,r,cl,np.array(['unknown']*5+['Cfb']*5),['Cfb'])
    assert m.sum()==5 and np.isfinite(pred['specialist']).all()
    a=pd.DataFrame({'climate':['Csa']*500,'area':['a']*500,'source_csv':np.arange(500).astype(str)})
    assert not eligible(a).eligible.any()
    print('OK: causal features, train-only support, exact fallback for unsupported climates',flush=True)


def descriptive(X,L,Y,leads,meta,out):
    """Tabelle descrittive per clima."""
    # Analisi descrittiva dell'eterogeneità sul fit: supporto per clima, tavole incrociate area/mese x clima,
    # scomposizione della varianza e prestazioni della persistenza per clima, area e lead time.
    support=climate_support(meta);support.to_csv(out/'fit_climate_support.csv',index=False)
    pd.crosstab(meta.area,meta.climate).to_csv(out/'fit_area_climate.csv')
    # Ricostruisce la data di origine (ultimo clear-sky storico) e il relativo mese per salvare windows.csv.gz.
    origin=(meta.start.to_numpy(dtype='datetime64[D]')+(X[:,0,COL['history_gap12']]+X[:,0,COL['history_gap23']]).astype('timedelta64[D]'))
    month=pd.Series(origin.astype('datetime64[M]').astype(str),index=meta.index)
    meta=meta.copy();meta['origin']=origin.astype(str);meta['origin_month']=month;meta.to_csv(out/'windows.csv.gz',index=False,compression='gzip')
    pd.crosstab(month,meta.climate).to_csv(out/'fit_month_climate.csv')
    summaries=[];strata=[];variance=[]
    for s in range(3):
        for j,index in enumerate(NAMES):
            y=Y[:,s,j];e=y-L[:,j];err=abs(e)
            # Scomposizione della varianza (eta^2 = varianza tra gruppi / varianza totale) per climate e per area.
            for variable,arr in [('target',y),('residual',e),('absolute_persistence_error',err)]:
                total=np.sum((arr-arr.mean())**2)
                for g in ('climate','area'):
                    tab=pd.DataFrame({'group':meta[g],'value':arr}).groupby('group').value.agg(['size','mean'])
                    frac=float(np.sum(tab['size']*(tab['mean']-arr.mean())**2)/total) if total else 0.
                    variance.append(dict(step=s+1,index=index,quantity=variable,group=g,between_fraction=frac))
            # Statistiche descrittive e di errore di persistenza per ciascun clima e per ciascuna area.
            for group,key in [('climate',meta.climate),('area',meta.area)]:
                for name,ids in key.groupby(key,sort=True).groups.items():
                    ids=np.asarray(ids,dtype=int);a=y[ids];r=e[ids];ld=leads[ids,s]
                    summaries.append(dict(group=group,key=name,step=s+1,index=index,n=len(ids),mean_target=a.mean(),std_target=a.std(),mean_residual=r.mean(),mae=np.abs(r).mean(),rmse=np.sqrt(np.mean(r*r)),mean_lead=ld.mean(),sum_abs=np.abs(r).sum(),sum_sq=r@r))
            # Stratificazione dell'errore di persistenza per clima e singolo giorno di lead time.
            for c,ids in meta.groupby('climate',sort=True).groups.items():
                ids=np.asarray(ids,dtype=int)
                for day in np.unique(leads[ids,s]):
                    k=ids[leads[ids,s]==day];r=e[k];strata.append(dict(climate=c,step=s+1,index=index,lead_days=int(day),n=len(k),n_areas=meta.area.iloc[k].nunique(),sum_abs=abs(r).sum(),sum_sq=r@r,mae=abs(r).mean(),rmse=np.sqrt(np.mean(r*r))))
    d=pd.DataFrame(summaries);d.to_csv(out/'fit_persistence_by_group.csv',index=False);pd.DataFrame(strata).to_csv(out/'fit_persistence_by_climate_lead.csv',index=False);pd.DataFrame(variance).to_csv(out/'fit_variance_decomposition.csv',index=False)
    # Aggrega MAE e RMSE per classe climatica sull'identica popolazione dei 9 target (3 step x 3 indici).
    q=d[d.group=='climate'].groupby('key').agg(n=('n','sum'),sum_abs=('sum_abs','sum'),sum_sq=('sum_sq','sum')).reset_index();q['mae']=q.sum_abs/q.n;q['rmse']=np.sqrt(q.sum_sq/q.n);q.to_csv(out/'fit_climate_persistence.csv',index=False)
    return meta


def probes(X,L,Y,meta,out):
    """Confronta i modelli generali e per clima sui fold."""
    # Esegue i probe Ridge (general, conditioned, specialist, persistence) sui 3 fold spaziali + 1 temporale
    # confrontando tutti i campioni di test (`all`) e il solo sottoinsieme di climi supportati (`supported`).
    rows=[];support_rows=[];man=[];c=meta.climate.to_numpy();a=meta.area.to_numpy()
    for protocol,fold,tr,te in folds(meta):
        # Determina i climi eleggibili sul solo fold di training e registra il confronto tra supporto train e test.
        es=eligible(meta[tr]);allowed=sorted(es.loc[es.eligible,'climate']);print(protocol,fold,int(tr.sum()),int(te.sum()),allowed,flush=True)
        ts=climate_support(meta[te]);q=es.merge(ts,on='climate',how='outer',suffixes=('_train','_test'));q['eligible']=q['eligible'].eq(True);q.insert(0,'fold',fold);q.insert(0,'protocol',protocol);support_rows.append(q)
        man.append(dict(protocol=protocol,fold=fold,n_train=int(tr.sum()),n_test=int(te.sum()),n_excluded=int((~(tr|te)).sum()),train_sha256=hash_ids(meta,tr),test_sha256=hash_ids(meta,te),train_areas=sorted(set(a[tr])),test_areas=sorted(set(a[te])),train_end=meta.end[tr].max(),test_start=meta.start[te].min(),eligible_climates=allowed,n_supported_test=int(np.isin(c[te],allowed).sum())))
        # Partiziona le righe di test in strati mutuamente esclusivi (area, clima, supported).
        keys=pd.DataFrame({'area':a[te],'climate':c[te],'supported':np.isin(c[te],allowed)})
        groups=keys.groupby(['area','climate','supported'],sort=True).indices
        for s in range(3):
            # Target del probe: residuo Y - ultima VI osservata.
            r=Y[:,s]-L;rt=r[tr];re=r[te]
            for block,cols in BLOCKS.items():
                # Standardizzazione fit-only sul blocco di feature selezionato e predizione delle 3 varianti + persistence.
                k=indices(cols);ztr,zte,_,_=transform(X[tr,s][:,k].astype(float),X[te,s][:,k].astype(float))
                pred,supported=climate_predict(ztr,zte,rt,c[tr],c[te],allowed)
                assert np.array_equal(supported,keys.supported.to_numpy())
                pred['persistence']=np.zeros_like(re)
                # Accumula somme di errore per strato (area, clima, supported) su ciascuno dei 3 indici VI.
                for variant,p in pred.items():
                    assert np.isfinite(p).all();e=re-p
                    for (area,cl,sup),ii in groups.items():
                        v=e[ii];ab=abs(v).sum(axis=0);sq=(v*v).sum(axis=0);bias=v.sum(axis=0)
                        rows.extend((protocol,fold,block,variant,s+1,index,area,cl,bool(sup),len(ii),ab[j],sq[j],bias[j]) for j,index in enumerate(NAMES))
    # Salva gli strati grezzi, il supporto per fold e tutte le viste aggregate (micro e macro per area/clima).
    d=pd.DataFrame(rows,columns=['protocol','fold','block','variant','step','index','area','climate','supported','n','sum_abs','sum_sq','sum_error'])
    d.to_csv(out/'probe_strata.csv',index=False);pd.concat(support_rows,ignore_index=True).to_csv(out/'fold_climate_support.csv',index=False)
    for scope,subset in [('all',d),('supported',d[d.supported])]:
        for name,groups in [('overall',['protocol','block','variant']),('climate',['protocol','block','variant','climate']),('step',['protocol','block','variant','step','index']),('area',['protocol','block','variant','area'])]:
            t=metrics(subset,groups);t.to_csv(out/f'probe_{scope}_{name}.csv',index=False)
            if name in ('area','climate'):
                t.groupby(groups[:-1],sort=False).agg(n_groups=(groups[-1],'nunique'),mae_macro=('mae','mean'),rmse_macro=('rmse','mean')).reset_index().to_csv(out/f'probe_{scope}_macro_{name}.csv',index=False)
    print(pd.read_csv(out/'probe_all_overall.csv').pivot(index=['block','variant'],columns='protocol',values='mae').round(6).to_string(),flush=True)
    return man


def main(src,out):
    """Esegue l'analisi e salva i risultati."""
    # Pipeline principale: test sintetici -> estrazione fit -> analisi descrittiva -> probe climatici -> summary.json.
    test();X,L,Y,leads,meta,summary=extract(src);meta=descriptive(X,L,Y,leads,meta,out);summary.update(scope='fit only',min_windows=MIN_WINDOWS,min_areas=MIN_AREAS,min_csv_groups=MIN_CSV,classes=CLASSES,ridge_alpha_per_training_row=RIDGE,blocks=BLOCKS,n_fit=len(meta),folds=probes(X,L,Y,meta,out),note='diagnostic; thresholds pre-set operational heuristics, not tuned; experts are independent local Ridge fits, not neural fine-tuning; identical global fold transform; exact general fallback for unknown/ineligible climates; no official evaluation')
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8');print(pd.read_csv(out/'fit_climate_support.csv').to_string(index=False),flush=True)

if __name__=='__main__':
    # Entrypoint CLI: richiede --data (cartella o zip del train) e --out (nuova cartella di output).
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False);p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);main(a.data,a.out)