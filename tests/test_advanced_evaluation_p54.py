"""Regressioni P.5.4, senza leggere il dataset ufficiale o addestrare modelli."""
from pathlib import Path
import tempfile
import unittest
import hashlib
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import pandas as pd
from src.evaluation.advanced_metrics import (summarize, lead_bins, paired_area_bootstrap, PROB_KEYS)
from src.evaluation.report_schema import METRIC_SCHEMA, WINDOW_COUNT_FIELDS, WINDOW_COUNTS_SCHEMA
from src.scripts.run_advanced_evaluation import (build_tables, verify_record, validation_rows, execute, source_sessions, population_from_dataset, TABLES, SCHEMA,
                                            RIDGE_NAMES, POINT_ONLY)
from src.scripts.verify_advanced_evaluation import verify
from src.scripts.pipeline import MODELS, INTERNAL, BASELINES, read_json, sha256, write_json


def population(split='train_val'):
    n=3
    ids=np.asarray([f'{split}:{i}' for i in range(n)])
    y=np.broadcast_to(np.array([.25,.5,.75],dtype=np.float32),(n,3,3)).copy()
    valid=np.ones_like(y,dtype=bool);valid[0,2,2]=False;y[~valid]=0
    return dict(ids=ids,y=y,valid=valid,last=np.zeros((n,3),np.float32),
                area=np.array(['a']+['b']*(n-1)),climate=np.array(['Csa']+['Dfb']*(n-1)),
                days=np.tile([5,11,35],(n,1)),climate_idx=np.array([4]+[7]*(n-1)),
                provenance=dict(split=split,n_windows=n,ids_sha256=hashlib.sha256(''.join(i+'\n' for i in ids).encode()).hexdigest()))


def preds(p, name):
    y=p['y'].astype(float);err=.125 if name in BASELINES else .0625
    q=y-err
    if name in POINT_ONLY:
        return np.repeat(q[...,None],3,axis=-1)
    return np.stack((q-.125,q,q+.125),axis=-1)


def summary(p, pred, kind='probabilistic'):
    rows, stats=summarize(p['y'],pred,p['valid'],p['last'],p['area'],p['climate'],p['days'],kind)
    return {(r['level'],r['group'],r['sub_group']):r for r in rows},stats


def report_fixture(folder,p,name='cnn_grud',ridge=False):
    pred=preds(p,name);split=p['provenance']['split'];kind='point_only' if name in POINT_ONLY else 'probabilistic'
    y=p['y'];m=p['valid'];yt=y[m].astype(float);yp=pred[m];q=np.array([.1,.5,.9]);d=yt[:,None]-yp
    overall=dict(mae=float(np.abs(d[:,1]).mean()),rmse=float(np.sqrt((d[:,1]**2).mean())),
                 crps_quantile_approx=float(2*np.maximum(q*d,(q-1)*d).mean()),
                 picp=float(((yt>=yp[:,0])&(yt<=yp[:,2])).mean()),mpiw=float((yp[:,2]-yp[:,0]).mean()))
    meta=dict(model_name=name,split=split,inference_only=False,data=p['provenance'],scaler={'source':'fit_only'},
              code={'code_sha256':'old-code'},checkpoint={'sha256':'ck'},baseline_fit={'split':'train'},
              distribution='point_only' if kind=='point_only' else 'oof')
    prefix=folder/f'{name}_{split}'
    report=Path(str(prefix)+'_metrics.json');write_json(report,dict(overall=overall,metadata=meta))
    arr=dict(sample_ids=p['ids'],y_true=y,target_valid=m,y_pred=pred,climate_idx=p['climate_idx'])
    if ridge:arr.update(last_clear_raw=p['last'],area=p['area'],lead_days=p['days'])
    else:arr.update(last_clear_target_raw=p['last'])
    path=Path(str(prefix)+'_predictions.npz');np.savez_compressed(path,**arr)
    return report,path,arr


class TestAdvancedEvaluationP54(unittest.TestCase):
    def test_lead_boundaries(self):
        np.testing.assert_array_equal(lead_bins([1,5,6,10,11,15,16,20,21,25,26,30,31]),[0,0,1,1,2,2,3,3,4,4,5,5,6])
        for days in ([0],[-1],[1.5]):
            with self.assertRaises(ValueError):lead_bins(days)

    def test_pooled_macro_area_index(self):
        p=population();y=p['y'];p['valid'][:]=True
        pred=np.repeat((y-np.array([.125,.375,.375])[:,None,None])[...,None],3,axis=-1)
        rows,_=summary(p,pred,'point_only')
        self.assertAlmostEqual(rows['overall','all','']['mae'],.875/3)
        self.assertAlmostEqual(rows['macro_area','all','']['mae'],.25)
        self.assertAlmostEqual(rows['macro_index','all','']['mae'],.875/3)
        self.assertEqual(rows['macro_area','all','']['n_groups_nonempty'],2)

    def test_tail_inclusive_and_missing_mask(self):
        p=population();p['y'][:]=0
        pred=np.broadcast_to(np.array([0.,.25,.5]),(3,3,3,3)).copy()
        p['y'][0,0,0]=-1;p['y'][1,0,0]=1;p['y'][1,0,1]=.5
        rows,_=summary(p,pred);r=rows['overall','all','']
        self.assertEqual(r['n_valid'],26);self.assertAlmostEqual(r['picp'],24/26)
        self.assertAlmostEqual(r['below_q10'],1/26);self.assertAlmostEqual(r['above_q90'],1/26)
        self.assertEqual(rows['by_lead','06-10','']['n_valid'],0)
        self.assertTrue(np.isnan(rows['by_lead','06-10','']['mae']))
        self.assertEqual(sum(v['n_valid'] for k,v in rows.items() if k[0]=='by_lead'),26)

    def test_missing_anchor_relmae(self):
        p=population();p['last'][0,:]=np.nan
        pred=preds(p,'cnn_grud');rows,_=summary(p,pred);r=rows['overall','all','']
        self.assertEqual(r['n_mase_valid'],18)
        y=p['y'][1:];m=p['valid'][1:]
        self.assertAlmostEqual(r['relmae_persistence'],np.abs(y-pred[1:,...,1])[m].sum()/np.abs(y)[m].sum())

    def test_point_only_no_prob_metrics(self):
        p=population();r,_=summary(p,preds(p,'persistence'),'point_only')
        for key in PROB_KEYS:
            self.assertTrue(np.isnan(r['overall','all',''][key]))
        self.assertTrue(
            np.isnan(
                r['overall', 'all', '']['quantile_crossing_rate']
            )
        )

    def test_wis_identity(self):
        p=population();pred=preds(p,'cnn_grud');r,_=summary(p,pred)
        y=p['y'][p['valid']];lo,med,hi=pred[p['valid']].T
        score=(.5*np.abs(y-med)+.1*((hi-lo)+10*np.maximum(lo-y,0)+10*np.maximum(y-hi,0)))/1.5
        self.assertAlmostEqual(r['overall','all','']['wis'],score.mean())

    def test_reject_crossing_bad_mask_bad_lead(self):
        p=population();pred=preds(p,'cnn_grud');pred[0,2,2,0]=10
        with self.assertRaises(ValueError):summary(p,pred)
        pred=preds(p,'cnn_grud');p['valid']=p['valid'].astype(float);p['valid'][0,0,0]=.5
        with self.assertRaises(ValueError):summary(p,pred)
        p=population();p['days'][0]=[5,5,10]
        with self.assertRaises(ValueError):summary(p,pred)

    def test_bootstrap_paired_reproducibility_weighting(self):
        a=[dict(area='a',n_valid=2,sum_abs=2.,sum_wis=1.),dict(area='b',n_valid=8,sum_abs=4.,sum_wis=2.)]
        b=[dict(r,sum_abs=r['sum_abs']/2,sum_wis=r['sum_wis']/2) for r in a]
        r=paired_area_bootstrap(a,b,'mae');s=paired_area_bootstrap(a[::-1],b[::-1],'mae')
        self.assertEqual(r,s);self.assertAlmostEqual(r['reference_score'],.6)
        self.assertAlmostEqual(r['candidate_score'],.3);self.assertEqual(r['relative_improvement_pct'],50.)
        self.assertEqual(r['relative_p025'],50.);self.assertEqual(r['relative_p975'],50.)
        self.assertEqual(r['status'],'fragile_few_areas')

    def test_bootstrap_zero_denominator_single_area_and_pair_guard(self):
        a=[dict(area='a',n_valid=2,sum_abs=0.,sum_wis=0.)]
        r=paired_area_bootstrap(a,a,'mae');self.assertEqual(r['status'],'insufficient_areas')
        self.assertTrue(np.isnan(r['relative_improvement_pct']));self.assertTrue(np.isnan(r['absolute_p025']))
        b=a+[dict(area='b',n_valid=2,sum_abs=1.,sum_wis=1.)]
        r=paired_area_bootstrap(b,b,'mae');self.assertLess(r['valid_relative_reps'],2000)
        self.assertTrue(np.isnan(r['relative_p025']))
        with self.assertRaises(ValueError):paired_area_bootstrap(a,[dict(a[0],n_valid=3)],'mae')
        with self.assertRaises(ValueError):paired_area_bootstrap(a,[dict(a[0],area='x')],'mae')

    def test_validation_rows(self):
        r=validation_rows([dict(model='x',split='train_val',level='overall',kind='probabilistic',debug=True,n_valid=2,mae=1.,wis=2.)])[0]
        self.assertEqual((r['n_valid'],r['mae'],r['wis']),(2,1.,2.))
        with self.assertRaises(ValueError):
            validation_rows([dict(model='x',split='train_val_s',level='overall',kind='probabilistic',debug=True,n_valid=2,mae=1.,wis=2.)])

    def test_record_tampered_metadata_and_population(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d);p=population();name=RIDGE_NAMES[1];r,z,arr=report_fixture(path,p,name,True)
            args=(path,name,'train_val',p,{'source':'fit_only'},'old-code','ck',{'split':'train'})
            verify_record(*args,ridge=True)
            for k,change in [('lead_days',np.array([[5,10,35]]*3)),('area',np.array(['b']*3)),('last_clear_raw',np.ones((3,3)))]:
                np.savez_compressed(z,**dict(arr,**{k:change}))
                with self.assertRaises(ValueError):verify_record(*args,ridge=True)
            np.savez_compressed(z,**arr)
            with self.assertRaises(ValueError):verify_record(*args[:5], 'wrong-code', *args[6:],ridge=True)

    def test_tables_and_output_verifier(self):
        pops={s:population(s) for s in INTERNAL}
        for pop in pops.values():
            pop['y'][0,0,0]=1.25  # valido nel Data Contract, escluso dalle metriche E.3.2
        records={(s,n):preds(p,n) for s,p in pops.items() for n in (*MODELS,*BASELINES,*RIDGE_NAMES)}
        tables=build_tables(records,pops,True)
        self.assertEqual(set(tables),set(TABLES));self.assertEqual(len(tables['comparison_validation.csv']),7)
        self.assertEqual(len(tables['paired_area_bootstrap.csv']),11)
        self.assertTrue(all(r['metric_schema']==METRIC_SCHEMA for rows in tables.values() for r in rows))
        for split,pop in pops.items():
            rows=[r for r in tables['population.csv'] if r['split']==split]
            self.assertEqual(sum(r['n_valid'] for r in rows), int(pop['valid'].sum())-1)
            self.assertEqual(sum(r['n_declared_valid'] for r in rows), int(pop['valid'].sum()))
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);out={}
            for file,rows in tables.items():
                pd.DataFrame(rows).to_csv(root/file,index=False);out[file]=dict(sha256=sha256(root/file),rows=len(rows))
            write_json(root/'session.json',dict(schema=SCHEMA,metric_schema=METRIC_SCHEMA,status='completed',scope='internal_only',outputs=out,inputs={},selection={s:p['provenance'] for s,p in pops.items()},bootstrap_seed=2026,bootstrap_reps=2000))
            verify(root)
            bootstrap_path = root / 'paired_area_bootstrap.csv'
            original = bootstrap_path.read_bytes()
            changed = pd.read_csv(bootstrap_path)
            changed.loc[0, 'absolute_p025'] = -999
            changed.to_csv(bootstrap_path, index=False)
            state = read_json(root / 'session.json')
            state['outputs'][bootstrap_path.name]['sha256'] = sha256(bootstrap_path)
            write_json(root / 'session.json', state)
            with self.assertRaisesRegex(ValueError, 'Bootstrap advanced evaluation'):
                verify(root)
            bootstrap_path.write_bytes(original)
            state['outputs'][bootstrap_path.name]['sha256'] = sha256(bootstrap_path)
            write_json(root / 'session.json', state)
            with (root/'metrics.csv').open('a') as f:f.write('tamper\n')
            with self.assertRaises(ValueError):verify(root)

    def test_population_from_timestamps_and_masks(self):
        h=np.zeros((3,21),dtype=np.float32);h[:,18:]=np.nan;h[0,18]=.25;h[2,19]=.5
        y=np.ones((3,3),dtype=np.float32);y[2,2]=np.nan
        w=SimpleNamespace(has_target=True,history=h,history_mask=~np.isfinite(h),target=y,target_mask=~np.isfinite(y),
            history_dates=np.array(['2018-01-01','2018-01-02','2018-01-03'],dtype='datetime64[D]'),
            target_dates=np.array(['2018-01-08','2018-01-14','2018-02-07'],dtype='datetime64[D]'),positions=np.array([4,10,34]))
        root=SimpleNamespace(split='train_val',_windows=[w],area=['a'],climate=['Csa'],sample_ids=['id'])
        with patch('src.preprocessing.contracts.dataset_indices',return_value=(root,[0])), \
                patch('src.preprocessing.contracts.dataset_provenance',return_value={'split':'train_val'}):
            p=population_from_dataset(root)
            np.testing.assert_array_equal(p['days'],[[5,11,35]])
            np.testing.assert_array_equal(p['last'],[[.25,.5,np.nan]])
            self.assertFalse(p['valid'][0,2,2]);self.assertEqual(p['y'][0,2,2],0.)
            w.positions[1]=9
            with self.assertRaises(ValueError):population_from_dataset(root)
            w.positions[1]=10;root.split='val_id'
            with self.assertRaises(ValueError):population_from_dataset(root)

    def test_complete_session_ingestion_and_repeat(self):
        import torch
        from src.protocol.experiment_manifest import MANIFEST_PATH, MANIFEST_SHA256
        from src.evaluation import advanced_runner as runner
        pops={s:population(s) for s in INTERNAL}; scaler={'source':'fit_only'}; fit={'split':'train','n_windows':6,'ids_sha256':'fit'}
        code={'code_sha256':'historical-p52','commit':'old','dirty':False}; rcode={'code_sha256':'historical-p53','commit':'old2','dirty':False}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);neural=root/'neural';ridge=root/'ridge';neural.mkdir();ridge.mkdir()
            manifest_bytes=MANIFEST_PATH.read_bytes(); digest=MANIFEST_SHA256
            self.assertEqual(hashlib.sha256(manifest_bytes).hexdigest(),digest)
            info={'sha256':digest,'subset_seed':2026}; reservation={s:{'areas':['reserved-'+s]} for s in INTERNAL}
            prov={'train':fit,'validation':{s:p['provenance'] for s,p in pops.items()},'calibration_reserved':reservation,'experiment_manifest':info}
            recipe=dict(seed=42,limit=128,epochs=1,batch=8,val_batch=8,num_workers=0,device='cpu',lr=.001,wd=.0001,dropout=.1,
                        fixed_manifest=True,manifest_sha256=digest,subset_seed=2026)
            write_json(neural/'scaler.json',scaler);write_json(ridge/'scaler.json',scaler)
            ns=dict(schema='greenearthnet.integration_session.v1',status='completed',scope='internal_only',debug=True,manifest_sha256=digest,
                    scaler_sha256=sha256(neural/'scaler.json'),code=code,runs={},comparison_rows=4*len(INTERNAL))
            for model in MODELS:
                folder=neural/model;folder.mkdir();(folder/'split_manifest.json').write_bytes(manifest_bytes)
                write_json(folder/'scaler.json',scaler);write_json(folder/'calibration_reserved.json',reservation)
                write_json(folder/'persistence_prob.json',{'fit_provenance':fit})
                ck=dict(schema='greenearthnet.integration.v1',name=model,args=recipe,debug=True,code=code,provenance=prov,scaler=scaler,calibration=None)
                torch.save(ck,folder/'best.pt'); csha=sha256(folder/'best.pt')
                ns['runs'][model]=dict(status='verified',backend='cpu',checkpoint_sha256=csha)
                for s,p in pops.items():
                    for n in (model,*BASELINES):
                        report,_,_=report_fixture(folder,p,n)
                        import json
                        r=json.loads(report.read_text());r['metadata'].update(code=code,checkpoint={'sha256':csha},baseline_fit=fit,device='cpu')
                        write_json(report,r)
            write_json(neural/'session.json',ns)
            (ridge/'split_manifest.json').write_bytes(manifest_bytes)
            folds=[dict(train_areas=[x for x in ('a','b','c') if x!=a],test_areas=[a],n_train=4,n_test=2) for a in ('a','b','c')]
            rc=dict(schema='greenearthnet.ridge.v1',fit=fit,limit=128,debug=True,manifest_sha256=digest,subset_seed=2026,scaler=scaler,
                    code_sha256=rcode['code_sha256'],runner_sha256='runner-old',oof={'folds':folds,'fit_ids_sha256':'fit'})
            write_json(ridge/'ridge.json',rc)
            rs=dict(schema='greenearthnet.ridge_session.v1',status='completed',scope='internal_only',limit=128,debug=True,manifest_sha256=digest,
                    subset_seed=2026,scaler_sha256=sha256(ridge/'scaler.json'),checkpoint_sha256=sha256(ridge/'ridge.json'),code=rcode,runner_sha256='runner-old')
            write_json(ridge/'session.json',rs)
            for s,p in pops.items():
                for name in RIDGE_NAMES:
                    report,_,_=report_fixture(ridge,p,name,True)
                    r=json.loads(report.read_text());r['metadata'].update(code=rcode,checkpoint={'sha256':rs['checkpoint_sha256']},baseline_fit=fit)
                    write_json(report,r)
            for file in ('comparison.csv','comparison_macro.csv'):
                pd.DataFrame([{'split':s,'model':n} for s in INTERNAL for n in RIDGE_NAMES]).to_csv(ridge/file,index=False)
            # Test di integrazione del formato: i dataset e code_identity sono fixture;
            # checkpoint, report, predizioni, hash e verificatore Ridge sono reali.
            with patch('src.config.DATA_DIR',root/'DATA'), patch('src.core.identity.code_identity',return_value={'code_sha256':'current-p54'}), \
                    patch.object(runner,'load_populations',return_value=(scaler,pops)):
                execute(neural,ridge,root/'out1');execute(neural,ridge,root/'out2')
                a=verify(root/'out1');b=verify(root/'out2')
                self.assertEqual(a['outputs'],b['outputs']);self.assertEqual(a['source_code']['neural'],code)
                self.assertNotEqual(a['code']['code_sha256'],code['code_sha256'])
                self.assertEqual(a['window_counts_schema'], WINDOW_COUNTS_SCHEMA)

                # Il verificatore rifiuta conteggi errati anche con un hash coerente.
                table_file = root / 'out1' / 'metrics.csv'
                table = pd.read_csv(table_file)
                table.loc[table.level == 'overall', 'n_windows_population'] += 1
                table.to_csv(table_file, index=False)
                a['outputs']['metrics.csv']['sha256'] = sha256(table_file)
                write_json(root / 'out1' / 'session.json', a)
                with self.assertRaisesRegex(ValueError, 'Finestre overall'):
                    verify(root / 'out1')

                # Le tabelle precedenti all'estensione conservano la lettura v2.
                del b['window_counts_schema']
                for filename in ('metrics.csv', 'area_stats.csv', 'comparison_validation.csv'):
                    path = root / 'out2' / filename
                    frame = pd.read_csv(path).drop(columns=[*WINDOW_COUNT_FIELDS, 'window_counts_schema'])
                    frame.to_csv(path, index=False)
                    b['outputs'][filename]['sha256'] = sha256(path)
                write_json(root / 'out2' / 'session.json', b)
                self.assertNotIn('window_counts_schema', verify(root / 'out2'))
                ns['scope']='official';write_json(neural/'session.json',ns)
                with self.assertRaises(ValueError):source_sessions(neural,ridge)
                with self.assertRaises(ValueError):verify(root/'out1')


if __name__=='__main__':unittest.main()
