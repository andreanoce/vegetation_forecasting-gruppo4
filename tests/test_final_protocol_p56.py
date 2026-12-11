"""Regressioni P.5.6: fixture sintetiche, nessun accesso a DATA ufficiale."""
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.protocol import final_protocol as f
from src.modeling.calibration import CalibratedModel, fit_interval_scale, scale_intervals, SCHEME, NOMINAL
from src.modeling.ensemble import EnsembleModel, SCHEME as ENSEMBLE_SCHEME, combine_raw_predictions, validate_weights
from src.config import TARGET_NAMES, QUANTILES
from src.protocol.experiment_manifest import MANIFEST_PATH
from src.scripts.pipeline import write_json, sha256
from src.scripts import final_protocol as final_cli
from src.protocol import final_workflow as cli
from src.evaluation.ridge import hash_ids

IDENTITY={'code_sha256':'a'*64,'protocol_sha256':'b'*64,'plan_sha256':sha256(f.PLAN),'commit':'x'}


def checkpoint(manifest,model='cnn_grud',seed=42,debug=False):
    args=dict(model=model,limit=128 if debug else 0,seed=seed,fixed_manifest=True,
              run_scope='exploratory' if debug else 'campaign',manifest_sha256=f.MANIFEST_SHA256,
              subset_seed=f.SUBSET_SEED,calibration_fraction=0,epochs=20,patience=5,lr_patience=2,lr_factor=.5,
              fixed_budget=False,val_reduction='equal',lr=.001,wd=.0001,dropout=.1,batch=256,val_batch=128,
              num_workers=0,device='cpu',ablation='none',hidden=128,channels=64,kernel=5)
    if model=='gru_compact':
        args.update(hidden=64);args.pop('channels');args.pop('kernel')
    elif model=='tcn_delay':
        args.update(hidden=64,n_blocks=3,ff_dim=128,taps=5,max_delay=30,stem_mult=2,delay_sigma=1.0)
        args.pop('channels');args.pop('kernel')
    return dict(name=model,debug=debug,args=args,code={'code_sha256':IDENTITY['code_sha256']},scaler={'example':'stats'},
                provenance=dict(train=f.expected_provenance(manifest,'fit'),
                  validation={'train_val':f.expected_provenance(manifest,'selection')},
                  calibration_reserved={'train_val':f.expected_provenance(manifest,'calibration')},
                  experiment_manifest=dict(sha256=f.MANIFEST_SHA256,subset_seed=f.SUBSET_SEED)),calibration=None,
                model={'weight':torch.tensor([1.,2.])})


class TestFinalProtocolP56(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name).resolve()
        self.manifest=f.load_manifest()

    def test_endpoints_fixed(self):
        endpoints=f.expected_endpoints(['cnn_grud','gru_compact'])
        self.assertEqual(len(endpoints),12)
        self.assertEqual(endpoints[-2:],['ensemble','ensemble_calibrated'])
        self.assertEqual(len(f.expected_endpoints(['cnn_grud','gru_compact'],include_ensemble=False)),10)
        self.assertEqual(f.expected_endpoints(['gru_compact','cnn_grud']),endpoints)
        with self.assertRaises(ValueError):f.expected_endpoints(['cnn_grud','cnn_grud'])

    def test_debug_rejected(self):
        with self.assertRaisesRegex(ValueError,'debug'):
            f.validate_full_checkpoint(checkpoint(self.manifest,debug=True),self.manifest,IDENTITY,{'example':'stats'},'cnn_grud',42,256,'cpu')

    def test_full_checkpoint_provenance_and_seed(self):
        ck=checkpoint(self.manifest)
        f.validate_full_checkpoint(ck,self.manifest,IDENTITY,ck['scaler'],'cnn_grud',42,256,'cpu')
        exploratory = deepcopy(ck)
        exploratory['args']['run_scope'] = 'exploratory'
        with self.assertRaisesRegex(ValueError, 'Ricetta'):
            f.validate_full_checkpoint(exploratory,self.manifest,IDENTITY,ck['scaler'],'cnn_grud',42,256,'cpu')
        for key in ('train','validation','calibration_reserved'):
            bad=deepcopy(ck);bad['provenance'][key]={}
            with self.assertRaises(ValueError):f.validate_full_checkpoint(bad,self.manifest,IDENTITY,ck['scaler'],'cnn_grud',42,256,'cpu')
        with self.assertRaises(ValueError):f.validate_full_checkpoint(ck,self.manifest,IDENTITY,ck['scaler'],'cnn_grud',43,256,'cpu')

    def test_tcn_delay_full_checkpoint(self):
        ck=checkpoint(self.manifest,'tcn_delay')
        recipe=f.validate_full_checkpoint(ck,self.manifest,IDENTITY,ck['scaler'],'tcn_delay',42,256,'cpu')
        self.assertEqual((recipe['hidden'],recipe['n_blocks'],recipe['ff_dim'],recipe['taps'],recipe['max_delay']),
                         (64,3,128,5,30))
        reduced=deepcopy(ck);reduced['args'].update(hidden=32,n_blocks=3,ff_dim=64,ablation='contrastive_aux')
        f.validate_full_checkpoint(reduced,self.manifest,IDENTITY,ck['scaler'],'tcn_delay',42,256,'cpu')
        for key,value in [('hidden',48),('taps',7),('max_delay',15),('delay_sigma',2.0)]:
            bad=deepcopy(ck);bad['args'][key]=value
            with self.assertRaises(ValueError):
                f.validate_full_checkpoint(bad,self.manifest,IDENTITY,ck['scaler'],'tcn_delay',42,256,'cpu')

    def test_recipe_budget_and_derived(self):
        ck=checkpoint(self.manifest)
        for key,value in [('batch',8),('epochs',1),('fixed_budget',True),('hidden',33),('lr',.01)]:
            bad=deepcopy(ck);bad['args'][key]=value
            with self.assertRaises(ValueError):f.validate_full_checkpoint(bad,self.manifest,IDENTITY,ck['scaler'],'cnn_grud',42,256,'cpu')
        ck['provenance']['finetuning']={'variant':'fine_tuned'}
        with self.assertRaises(ValueError):f.validate_full_checkpoint(ck,self.manifest,IDENTITY,ck['scaler'],'cnn_grud',42,256,'cpu')

    def test_history(self):
        ck=checkpoint(self.manifest);p=self.manifest['partitions'];history=[]
        for i in range(1,7):
            v={'train_val':dict(loss=.1+i*.01,optimizer_steps=0,skipped_batches=0,n_valid=9*p['selection']['n_windows'])}
            history.append(dict(epoch=i,train=dict(loss=.2,optimizer_steps=158,skipped_batches=0,n_valid=9*p['fit']['n_windows']),
                        validation=v,selection_reduction='equal',selection_loss=.1+i*.01,lr_used=.001,lr=.001,fixed_budget=False))
        ck.update(epoch=1,validation=history[0]);f.validate_history(ck,history,self.manifest,256)
        with self.assertRaises(ValueError):f.validate_history(ck,history[:2],self.manifest,256)
        bad=deepcopy(history);bad[1]['train']['optimizer_steps']=157
        with self.assertRaises(ValueError):f.validate_history(ck,bad,self.manifest,256)
        bad=deepcopy(history);bad[1]['train']['n_valid']-=1
        with self.assertRaisesRegex(ValueError, "Supporto fit incompleto"):
            f.validate_history(ck,bad,self.manifest,256)

    def approval(self, designated_endpoint='cnn_grud_calibrated'):
        evidence=self.root/'evidence.json';write_json(evidence,{'ok':True})
        c=dict(schema=f.CAMPAIGN_SCHEMA,metric_schema=f.METRIC_SCHEMA,status='completed_internal',scope='internal_only',debug=False,
               manifest_sha256=f.MANIFEST_SHA256,identity=IDENTITY,device='cpu',batch=256,val_batch=128,
               completed_stages=['M0','M1','M2','M3','M4'],scientific_runs=20,scientific_epochs=200,scientific_steps=31600,
               finalists={m:{s:'/not-used/'+m+s for s in f.SEEDS} for m in ('cnn_grud','gru_compact')},
               inputs=f.pin_external([evidence]))
        cp=self.root/'summary.json';write_json(cp,c)
        a=dict(schema=f.APPROVAL_SCHEMA,decision='approve_selection_freeze',approved_by=['A','B','C'],approved_on='fixture',
               selection_reason='fixture',conventions_confirmed=True,**f.frozen_metric_identity(),
               campaign_summary=str(cp),campaign_summary_sha256=sha256(cp),designated_endpoint=designated_endpoint)
        ap=self.root/'approval.json';write_json(ap,a);return ap,a,cp,c

    def test_approval_and_summary_gates(self):
        ap,a,cp,c=self.approval();f.read_approval(ap,IDENTITY)
        write_json(ap,dict(a,designated_endpoint='ensemble_calibrated'))
        f.read_approval(ap,IDENTITY)
        for key,val in [('approved_by',['A']),('conventions_confirmed',False),('designated_endpoint','tft_calibrated'),
                        ('designated_endpoint','ensemble'),('wis_support_ratified',False),('metric_schema','legacy'),
                        ('conventions',f.LEGACY_CONVENTIONS),('schema',f.LEGACY_APPROVAL_SCHEMA)]:
            write_json(ap,dict(a,**{key:val}))
            with self.assertRaises(ValueError):f.read_approval(ap,IDENTITY)
        write_json(ap,a);c['debug']=True;write_json(cp,c);a['campaign_summary_sha256']=sha256(cp);write_json(ap,a)
        with self.assertRaises(ValueError):f.read_approval(ap,IDENTITY)

    def test_hash_and_source_tamper(self):
        p=self.root/'file.json';write_json(p,{'x':1});pins=f.pin_external([p]);f.check_external(pins)
        write_json(p,{'x':2})
        with self.assertRaises(ValueError):f.check_external(pins)
        with self.assertRaises(ValueError):f.read_selection(p,'0'*64,current=IDENTITY)

    def test_ridge_calibration_bank_uses_only_valid_anchored(self):
        y=np.arange(36,dtype=float).reshape(4,3,3);point=np.zeros_like(y);mask=np.ones(y.shape,bool);mask[0,0,0]=False
        last=np.ones((4,3));last[1,0]=np.nan;y[0,0,0]=np.nan
        b=f.ridge_calibration_bank(dict(y=y,valid=mask,last=last),point,fit={},parent_digest='x',selection_digest='y')
        self.assertEqual(b['counts'][0][0],2);self.assertEqual(b['counts'][1][0],3)
        np.testing.assert_array_equal(b['offsets'][0][0],np.quantile(y[2:,0,0],[.1,.5,.9]))

    def test_parent_immutable(self):
        ck=checkpoint(self.manifest);d=deepcopy(ck);d['calibration']=dict(parent_sha256='p',selection_freeze_sha256='s',factors=[1.,2.,3.],scheme=SCHEME,nominal=NOMINAL,scale='raw',target_names=list(TARGET_NAMES),quantiles=list(QUANTILES),fit=ck['provenance']['calibration_reserved'],n_valid=[4,4,4])
        f.validate_calibration_record(d,ck,'p','s');d['model']['weight'][0]=99
        with self.assertRaises(ValueError):f.validate_calibration_record(d,ck,'p','s')

    def fixture_selection(self, legacy=False, designated_endpoint='cnn_grud_calibrated'):
        """Freeze ridotto in tempfile: nessun accesso ai dataset."""
        sp=self.root/'selection';sp.mkdir()
        m=deepcopy(self.manifest);families=['cnn_grud','gru_compact']
        roles=('selection','calibration');arrays={}
        for i,r in enumerate(roles):
            ids=np.array([r+'1',r+'2'])
            y=np.full((2,3,3),.4+i*.1,dtype=np.float32)
            valid=np.ones(y.shape,bool);last=np.full((2,3),.3,dtype=np.float32)
            if r=='calibration':
                y[0,0,0]=1.25
                valid[0,0,1]=False;y[0,0,1]=0.
            area=np.array([r+'-a',r+'-b'])
            m['partitions'][r].update(n_windows=2,ids_sha256=hash_ids(ids),areas=sorted(area.tolist()))
            for k,v in dict(ids=ids,y=y,valid=valid,last=last,area=area,
                            climate=np.array(['Csa','Csa']),days=np.array([[5,10,20],[5,11,25]])).items():
                arrays[r+'__'+k]=v
        ap,a,cp,c=self.approval(designated_endpoint=designated_endpoint)
        if legacy:
            a=dict(a,schema=f.LEGACY_APPROVAL_SCHEMA,conventions=f.LEGACY_CONVENTIONS)
            a.pop('metric_schema');a.pop('wis_support_ratified')
            c=dict(c,schema=f.LEGACY_CAMPAIGN_SCHEMA);c.pop('metric_schema')
            write_json(cp,c);a['campaign_summary_sha256']=sha256(cp);write_json(ap,a)
        shutil.copyfile(ap,sp/'approval.json');shutil.copyfile(cp,sp/'campaign_summary.json')
        for name in ('scaler.json','persistence_prob.json'):
            write_json(sp/name,{'fixture':True})
        write_json(sp/'ridge.json',dict(history={},oof=dict(offsets=np.broadcast_to([-.1,0.,.1],(3,3,3)).tolist())))
        shutil.copyfile(MANIFEST_PATH,sp/'split_manifest.json');shutil.copyfile(f.PLAN,sp/'experiment_plan.json')
        if legacy:
            historical = deepcopy(m)
            historical['schema'] = 'greenearthnet.experiment_split.v1'
            for role in roles:
                old = historical['partitions'].pop(role)
                historical['partitions'][role+'_s'] = old
                historical['partitions'][role+'_t'] = old
            write_json(sp/'split_manifest.json', historical)
        finalists={}
        for model in families:
            torch.save(checkpoint(m,model),sp/(model+'.pt'))
            finalists[model]={seed:dict(run=c['finalists'][model][seed],
                                       checkpoint_sha256=sha256(sp/(model+'.pt')),recipe={}) for seed in f.SEEDS}
        identity=dict(conventions=f.LEGACY_CONVENTIONS) if legacy else dict(approval_path=str(ap),**f.frozen_metric_identity())
        s=dict(schema=f.LEGACY_SELECTION_SCHEMA if legacy else f.SELECTION_SCHEMA,
               scope='internal_only',debug=False,identity=IDENTITY,manifest_sha256=sha256(sp/'split_manifest.json'),
               finalists=finalists,device='cpu',batch=256,val_batch=128,designated_endpoint=designated_endpoint,
               endpoints=f.expected_endpoints(families,include_ensemble=not legacy),
               source_evidence={**f.pin_external([ap,cp]),**c['inputs']},
               artifacts=f.pin_local(sp,[p.name for p in sp.iterdir()]),**identity)
        write_json(sp/'selection.json',s);sd=sha256(sp/'selection.json')
        return sp,sd,m,s,arrays

    def write_calibration_session(self,fp,sd,fd,status='completed',legacy=False):
        state=dict(schema=f.LEGACY_CALIBRATION_SESSION_SCHEMA if legacy else f.CALIBRATION_SESSION_SCHEMA,
                   status=status,final_sha256=fd,selection_sha256=sd)
        if not legacy:state.update(f.frozen_metric_identity())
        write_json(fp/'session.json',state)

    def fixture_final(self, legacy=False, designated_endpoint='cnn_grud_calibrated'):
        """Artefatti realistici di entrambi i freeze; fit solo su calibration sintetica."""
        import pandas as pd
        sp,sd,m,s,arrays=self.fixture_selection(legacy=legacy,designated_endpoint=designated_endpoint)
        fp=self.root/'final';fp.mkdir()
        families=sorted(s['finalists']);roles=('selection','calibration')
        calroles=('calibration',)
        join=lambda k:np.concatenate([arrays[r+'__'+k] for r in calroles])
        for model in families:
            for r in roles:
                y=arrays[r+'__y'];pred=np.stack([y-.2,y+.05,y+.2],axis=-1).astype(np.float32);arrays[r+'__'+model]=pred
            pred=join(model);factors,counts=fit_interval_scale(dict(y_pred=pred,y_true=join('y'),target_valid=join('valid')))
            ck=torch.load(sp/(model+'.pt'),weights_only=True);ck['calibration']=dict(parent_sha256=sha256(sp/(model+'.pt')),
                        selection_freeze_sha256=sd,factors=factors,n_valid=counts,fit=ck['provenance']['calibration_reserved'],
                        scheme=SCHEME,nominal=NOMINAL,scale='raw',target_names=list(TARGET_NAMES),quantiles=list(QUANTILES))
            torch.save(ck,fp/(model+'_calibrated.pt'))
            for r in roles:arrays[r+'__'+model+'_calibrated']=scale_intervals(torch.as_tensor(arrays[r+'__'+model]),factors).numpy()
        if not legacy:
            ens_weights=list(validate_weights(len(families)))
            for r in roles:
                arrays[r+'__ensemble']=combine_raw_predictions([arrays[r+'__'+model] for model in families],ens_weights)
            ens_factors,ens_counts=fit_interval_scale(dict(y_pred=join('ensemble'),y_true=join('y'),target_valid=join('valid')))
            ens_record=dict(
                scheme=SCHEME,ensemble_scheme=ENSEMBLE_SCHEME,scale='raw',nominal=NOMINAL,
                target_names=list(TARGET_NAMES),quantiles=list(QUANTILES),
                members=families,weights=ens_weights,
                member_sha256={model:sha256(sp/(model+'.pt')) for model in families},
                factors=ens_factors,n_valid=ens_counts,
                fit={'train_val':f.expected_provenance(m,'calibration')},
                selection_freeze_sha256=sd,
            )
            write_json(fp/'ensemble_calibration.json',ens_record)
            for r in roles:
                arrays[r+'__ensemble_calibrated']=scale_intervals(torch.as_tensor(arrays[r+'__ensemble']),ens_factors).numpy()
        for r in roles:
            arrays[r+'__ridge_history_point']=np.repeat(np.full((*arrays[r+'__y'].shape,1),.3,dtype=np.float64),3,axis=-1)
        bank=f.ridge_calibration_bank(dict(y=join('y'),valid=join('valid'),last=join('last')),join('ridge_history_point')[...,1],
                fit={'train_val':f.expected_provenance(m,'calibration')},parent_digest=sha256(sp/'ridge.json'),selection_digest=sd)
        for r in roles:
            point=arrays[r+'__ridge_history_point']
            arrays[r+'__ridge_history_oof']=point+np.array([-.1,0.,.1])
            arrays[r+'__ridge_history_calibrated']=point+np.asarray(bank['offsets'])
        write_json(fp/'ridge_calibration.json',bank);np.savez_compressed(fp/'calibration_predictions.npz',**arrays)
        if legacy:
            # La tabella storica non viene ricalcolata con la semantica nuova.
            (fp/'calibration_metrics.csv').write_text('crps,mase\\n0.1,1.0\\n',encoding='utf-8')
        else:
            rows=[]
            names=[n for model in families for n in (model,model+'_calibrated')]
            names+=['ensemble','ensemble_calibrated']
            names+=['ridge_history_point','ridge_history_oof','ridge_history_calibrated']
            for r in roles:
                pop={k:arrays[r+'__'+k] for k in ('ids','y','valid','last','area','climate','days')}
                for name in names:
                    rr,_=cli.metric_rows(pop,arrays[r+'__'+name],name,r,
                                         'point_only' if name in f.POINT_ONLY else 'probabilistic')
                    rows.extend(rr)
            pd.DataFrame(rows).to_csv(fp/'calibration_metrics.csv',index=False)
        write_json(sp/'calibration_started.json',dict(selection_sha256=sd,calibration_dir=str(fp)))
        identity={} if legacy else dict(
            f.frozen_metric_identity(),
            calibration_started_sha256=sha256(sp/'calibration_started.json')
        )
        final=dict(schema=f.LEGACY_FINAL_SCHEMA if legacy else f.FINAL_SCHEMA,
                   scope='official_frozen',debug=False,identity=IDENTITY,manifest_sha256=s['manifest_sha256'],
                   selection_path=str(sp/'selection.json'),selection_sha256=sd,endpoints=s['endpoints'],designated_endpoint=s['designated_endpoint'],
                   splits=list(f.OFFICIAL),device='cpu',val_batch=128,artifacts=f.pin_local(fp,[p.name for p in fp.iterdir()]),**identity)
        write_json(fp/'final.json',final);fd=sha256(fp/'final.json')
        self.write_calibration_session(fp,sd,fd,legacy=legacy)
        return fp/'final.json',fd,m,final

    def test_synthetic_double_freeze_and_recompute(self):
        path,digest,m,final=self.fixture_final()
        with patch.object(f,'load_manifest',return_value=m):
            f.read_final(path,digest,current=IDENTITY)
        # Changing a calibrated factor and updating its file SHA still fails the independent recomputation.
        ckpath=path.parent/'cnn_grud_calibrated.pt';ck=torch.load(ckpath,weights_only=True);ck['calibration']['factors'][0]+=1.;torch.save(ck,ckpath)
        final['artifacts'][ckpath.name]=sha256(ckpath);write_json(path,final);new=sha256(path)
        self.write_calibration_session(path.parent,final['selection_sha256'],new)
        with patch.object(f,'load_manifest',return_value=m):
            with self.assertRaisesRegex(ValueError,'Fattori non riproducibili'):f.read_final(path,new,current=IDENTITY)

    def test_calibration_marker_tamper_rejected(self):
        path,digest,m,final=self.fixture_final()
        marker=Path(final['selection_path']).parent/'calibration_started.json'
        with patch.object(f,'load_manifest',return_value=m):
            f.read_final(path,digest,current=IDENTITY)
            record=json.loads(marker.read_text())
            record['modified']=True
            write_json(marker,record)
            with self.assertRaisesRegex(ValueError,'Registro calibration alterato'):
                f.read_final(path,digest,current=IDENTITY)

    def test_ensemble_designated_and_factor_tamper_rejected(self):
        path,digest,m,final=self.fixture_final(designated_endpoint='ensemble_calibrated')
        with patch.object(f,'load_manifest',return_value=m):
            _,loaded,_,_=f.read_final(path,digest,current=IDENTITY)
            self.assertEqual(loaded['designated_endpoint'],'ensemble_calibrated')
        ens_path=path.parent/'ensemble_calibration.json'
        ens_cal=json.loads(ens_path.read_text(encoding='utf-8'))
        ens_cal['factors'][0]+=1.
        write_json(ens_path,ens_cal)
        final['artifacts'][ens_path.name]=sha256(ens_path);write_json(path,final);new=sha256(path)
        self.write_calibration_session(path.parent,final['selection_sha256'],new)
        with patch.object(f,'load_manifest',return_value=m):
            with self.assertRaisesRegex(ValueError,'Fattori ensemble non riproducibili'):
                f.read_final(path,new,current=IDENTITY)

    def test_failed_calibration_and_endpoint_changes_rejected(self):
        path,digest,m,final=self.fixture_final()
        self.write_calibration_session(path.parent,final['selection_sha256'],digest,status='failed')
        with self.assertRaises(ValueError):f.read_final(path,digest,current=IDENTITY)
        final['endpoints'].append('other');write_json(path,final);new=sha256(path)
        self.write_calibration_session(path.parent,final['selection_sha256'],new)
        with self.assertRaises(ValueError):f.read_final(path,new,current=IDENTITY)

    def test_official_gate_before_access(self):
        with patch.object(f,'read_final',side_effect=ValueError('bad freeze')) as guard,patch.object(cli,'load_endpoints') as loader:
            with self.assertRaises(ValueError):cli.evaluate_official('bad','0'*64)
            guard.assert_not_called();loader.assert_not_called()
            with self.assertRaisesRegex(ValueError,'bad freeze'):cli.evaluate_official('bad','0'*64,execute=True)
            guard.assert_called_once();loader.assert_not_called()

    def test_simulated_official_report_path(self):
        import pandas as pd
        from src.scripts.verify_official_evaluation import verify
        path,digest,m,final=self.fixture_final()
        families=final['endpoints']
        def make_pop(split):
            y=np.full((2,3,3),.4,dtype=np.float32)
            y[0,0,0]=1.25
            return dict(ids=np.array([split+'1',split+'2']),y=y,valid=np.ones(y.shape,bool),
                        last=np.full((2,3),.3,dtype=np.float32),area=np.array(['a','b']),climate=np.array(['Csa','Csa']),
                        climate_idx=np.array([4,4]),days=np.array([[5,10,20],[5,10,25]]),
                        provenance={'split':split,'n_windows':2,'ids_sha256':hash_ids([split+'1',split+'2'])})
        class FixtureDataset:
            def __init__(self,split,*,allow_official_evaluation,**kw):
                if allow_official_evaluation is not True:
                    raise AssertionError('Accesso ufficiale privo del gate.')
                self.split=split
            def __len__(self):return 2
        def predictions(ds,pop,*args):
            result={}
            for name in families:
                y=pop['y']+.03
                result[name]=np.stack([y,y,y],axis=-1) if name in f.POINT_ONLY else np.stack([y-.1,y,y+.1],axis=-1)
            return result
        with patch.object(f,'load_manifest',return_value=m),patch.object(f,'protocol_identity',return_value=IDENTITY), \
             patch.object(f,'OFFICIAL_COUNTS',{s:2 for s in f.OFFICIAL}),patch.object(cli,'load_manifest',return_value=m), \
             patch.object(cli,'verify_metadata_snapshot'),patch.object(cli,'load_endpoints',return_value=(None,'cpu',{},None,None)), \
             patch('src.preprocessing.dataset.GreenEarthNetDataset',FixtureDataset),patch.object(cli,'population',side_effect=lambda ds,_:make_pop(ds.split)), \
             patch.object(cli,'final_predictions',side_effect=predictions):
            out=cli.evaluate_official(path,digest,execute=True)
            with patch('src.preprocessing.dataset.GreenEarthNetDataset', side_effect=AssertionError('Accesso ai dataset')):
                verified = verify(path, digest, out, session_sha256=sha256(out/'session.json'))
                csv = out/'paired_area_bootstrap.csv'
                altered = pd.read_csv(csv)
                altered.loc[0, 'absolute_p975'] = 999
                altered.to_csv(csv, index=False)
                verified['artifacts'][csv.name] = sha256(csv)
                write_json(out/'session.json', verified)
                with self.assertRaisesRegex(ValueError, 'Bootstrap ufficiale'):
                    verify(path, digest, out)
            rows=pd.read_csv(out/'comparison.csv')
            self.assertEqual(len(rows),36)
            point=rows[rows.kind=='point_only']
            prob=rows[rows.kind=='probabilistic']
            self.assertTrue(point[['wis','crps','coverage','crossing_rate']].isna().all().all())
            self.assertTrue((rows.n_valid==17).all())
            self.assertTrue((rows.n_items==17).all())
            self.assertTrue((rows.metric_schema==f.METRIC_SCHEMA).all())
            self.assertTrue((prob.wis!=prob.crps).all())
            np.testing.assert_allclose(rows.mae,.03,rtol=1e-5)
            for name in ('metrics.csv','area_stats.csv','paired_area_bootstrap.csv'):
                table=pd.read_csv(out/name)
                self.assertTrue((table.metric_schema==f.METRIC_SCHEMA).all())
            self.assertEqual(len(list(out.glob('*_predictions.npz'))),36)
            session=json.loads((out/'session.json').read_text())
            self.assertEqual(session['status'],'completed')
            self.assertEqual(session['schema'],f.OFFICIAL_SESSION_SCHEMA)
            self.assertEqual(session['metric_schema'],f.METRIC_SCHEMA)
            with self.assertRaises(ValueError):cli.evaluate_official(path,digest,execute=True,retry_reason='retry')

    @unittest.skipUnless(os.name == "posix", "Recovery del PID POSIX")
    def test_official_interruption_preserves_running_record(self):
        from src.protocol import session_recovery as recovery

        attempt = cli.official_dir(self.root, 'digest', None)
        state = attempt / 'session.json'
        write_json(state, dict(schema=f.OFFICIAL_SESSION_SCHEMA, status='running',
                               final_sha256='digest', **f.frozen_metric_identity()))
        original = sha256(state)
        with self.assertRaisesRegex(ValueError, 'recovery richiesto'):
            cli.official_dir(self.root, 'digest', 'fixture')
        with recovery.exclusive(self.root, lock_name='.official.lock'):
            with patch.object(recovery, 'process_is_alive', return_value=False):
                recovery.recover_lock(self.root, '.official.lock', reason='fixture', workers_stopped=True,
                                      interrupted=[state])
        next_attempt = cli.official_dir(self.root, 'digest', 'fixture')
        self.assertEqual(next_attempt.name, 'official_attempt_002')
        self.assertEqual(sha256(state), original)

    def test_retry_technical_only(self):
        p=cli.official_dir(self.root,'hash',None);write_json(p/'session.json',dict(schema=f.OFFICIAL_SESSION_SCHEMA,status='failed',final_sha256='hash',**f.frozen_metric_identity()))
        with self.assertRaises(ValueError):cli.official_dir(self.root,'hash',None)
        with self.assertRaises(ValueError):cli.official_dir(self.root,'other','technical')
        q=cli.official_dir(self.root,'hash','technical');write_json(q/'session.json',dict(schema=f.OFFICIAL_SESSION_SCHEMA,status='completed',final_sha256='hash',**f.frozen_metric_identity()))
        with self.assertRaises(ValueError):cli.official_dir(self.root,'hash','technical')

    def test_freeze_rejects_pending_wis_before_dataset(self):
        ap,a,cp,c=self.approval()
        a['wis_support_ratified']=False;write_json(ap,a)
        with (patch.object(f,'protocol_identity',return_value=IDENTITY),
              patch.object(cli,'verify_metadata_snapshot') as metadata,
              patch('src.evaluation.advanced_sessions.load_populations') as data):
            with self.assertRaisesRegex(ValueError,'Ratifica'):
                cli.freeze(ap,self.root/'unused')
            metadata.assert_not_called();data.assert_not_called()
        self.assertFalse((self.root/'unused').exists())

    def test_calibration_producer_synthetic_double_freeze(self):
        from types import SimpleNamespace
        sp,sd,m,s,arrays=self.fixture_selection()
        roles=('selection','calibration')
        pops={}
        for role in roles:
            pop={k:arrays[role+'__'+k] for k in ('ids','y','valid','last','area','climate','days')}
            p=f.expected_provenance(m,role);p.pop('areas',None);pop['provenance']=p
            pops[role]=pop
        scaler=SimpleNamespace(source='fit_only',provenance={'fit_id_sha256':m['scaler_fit_id_sha256']},
                               to_dict=lambda:{'example':'stats'})

        class _DummyModule(torch.nn.Module):
            output_is_normalized = False

            def __init__(self, ck):
                super().__init__()
                self.ck = ck
                self.name = ck['name']

        def load(path,device):
            ck=torch.load(path,map_location='cpu',weights_only=True)
            return _DummyModule(ck),scaler,ck

        def forecast(model,ds,sc,device,batch,pop):
            if isinstance(model,CalibratedModel):
                base=forecast(model.model,ds,sc,device,batch,pop)
                return scale_intervals(torch.as_tensor(base),model.factors).numpy()
            if isinstance(model,EnsembleModel):
                member_preds=[forecast(member,ds,sc,device,batch,pop) for member in model.members]
                return combine_raw_predictions(member_preds,model.weights.tolist())
            y=pop['y'];raw=np.stack([y-.2,y+.05,y+.2],axis=-1).astype(np.float32)
            c=model.ck['calibration']
            return raw if c is None else scale_intervals(torch.as_tensor(raw),c['factors']).numpy()

        def ridge_inputs(ds):
            return np.zeros((len(pops[ds]['y']),3,len(cli.H))),pops[ds]['last']

        def point(model,x,last):
            return np.full((len(x),3,3),.3,dtype=np.float64)

        def quantiles(model,x,last,bank):
            offsets=np.zeros((3,3,3)) if bank is None else np.asarray(bank['offsets'])
            return point(model,x,last)[...,None]+offsets

        with (patch.object(f,'protocol_identity',return_value=IDENTITY),
              patch.object(f,'load_manifest',return_value=m),
              patch.object(cli,'load_manifest',return_value=m),
              patch.object(cli,'verify_metadata_snapshot'),
              patch.object(cli,'select_device',return_value='cpu'),
              patch('src.preprocessing.scaler.ArcsinhScaler.from_json',return_value=scaler),
              patch('src.modeling.training.load_checkpoint',side_effect=load),
              patch.object(cli,'internal_datasets',return_value={r:r for r in roles}),
              patch.object(cli,'population',side_effect=lambda ds,_:pops[ds]),
              patch.object(cli,'evaluate_neural',side_effect=forecast),
              patch.object(cli,'ridge_inputs',side_effect=ridge_inputs),
              patch.object(cli,'predict_point',side_effect=point),
              patch.object(cli,'predict_quantiles',side_effect=quantiles)):
            path,digest=cli.calibrate(sp/'selection.json',sd,self.root/'generated')
            _,final,_,_=f.read_final(path,digest,current=IDENTITY)
            self.assertEqual(final['schema'],f.FINAL_SCHEMA)
            self.assertEqual(final['metric_schema'],f.METRIC_SCHEMA)
            self.assertIn('ensemble_calibration.json',final['artifacts'])
            self.assertEqual(json.loads((path.parent/'session.json').read_text())['status'],'completed')
            with self.assertRaisesRegex(ValueError,'Tentativo'):
                cli.calibrate(sp/'selection.json',sd,self.root/'second')
        self.assertFalse((self.root/'second').exists())

    def test_campaign_legacy_and_schema_mismatch_rejected(self):
        ap,a,cp,c=self.approval()
        for update in (dict(schema=f.LEGACY_CAMPAIGN_SCHEMA),dict(metric_schema='legacy')):
            write_json(cp,dict(c,**update))
            write_json(ap,dict(a,campaign_summary_sha256=sha256(cp)))
            with self.assertRaisesRegex(ValueError,'Campagna'):
                f.read_approval(ap,IDENTITY)

    def test_copied_approval_must_still_be_ratified(self):
        sp,sd,m,s,arrays=self.fixture_selection()
        f.read_selection(sp/'selection.json',sd,current=IDENTITY)
        a=json.loads((sp/'approval.json').read_text())
        a['wis_support_ratified']=False
        write_json(sp/'approval.json',a)
        s['artifacts']['approval.json']=sha256(sp/'approval.json')
        write_json(sp/'selection.json',s)
        with self.assertRaisesRegex(ValueError,'Ratifica'):
            f.read_selection(sp/'selection.json',sha256(sp/'selection.json'),current=IDENTITY)

    def test_copied_approval_source_identity(self):
        sp,sd,m,s,arrays=self.fixture_selection()
        a=json.loads((sp/'approval.json').read_text())
        a['selection_reason']='modified but nonempty'
        write_json(sp/'approval.json',a)
        s['artifacts']['approval.json']=sha256(sp/'approval.json')
        write_json(sp/'selection.json',s)
        with self.assertRaisesRegex(ValueError,'Approvazione congelata'):
            f.read_selection(sp/'selection.json',sha256(sp/'selection.json'),current=IDENTITY)

    def test_final_metric_identity_cannot_change(self):
        path,digest,m,final=self.fixture_final()
        final['metric_schema']='legacy'
        write_json(path,final);new=sha256(path)
        self.write_calibration_session(path.parent,final['selection_sha256'],new)
        with self.assertRaisesRegex(ValueError,'Schema o convenzioni'):
            f.read_final(path,new,current=IDENTITY)

    def test_calibration_csv_tamper_even_if_rehashed(self):
        import pandas as pd
        path,digest,m,final=self.fixture_final()
        table_path=path.parent/'calibration_metrics.csv'
        table=pd.read_csv(table_path)
        row=table.index[(table.level=='overall') & (table.kind=='probabilistic')][0]
        table.loc[row,'wis']+=.5
        table.to_csv(table_path,index=False)
        final['artifacts'][table_path.name]=sha256(table_path);write_json(path,final);new=sha256(path)
        self.write_calibration_session(path.parent,final['selection_sha256'],new)
        with patch.object(f,'load_manifest',return_value=m):
            with self.assertRaisesRegex(ValueError,'Metriche calibration non riproducibili'):
                f.read_final(path,new,current=IDENTITY)

    def test_calibration_npz_selection_ids_tamper(self):
        path,digest,m,final=self.fixture_final()
        npz=path.parent/'calibration_predictions.npz'
        with np.load(npz,allow_pickle=False) as z:
            arrays={k:z[k] for k in z.files}
        arrays['selection__ids']=np.array(['wrong1','wrong2'])
        np.savez_compressed(npz,**arrays)
        final['artifacts'][npz.name]=sha256(npz);write_json(path,final);new=sha256(path)
        self.write_calibration_session(path.parent,final['selection_sha256'],new)
        with patch.object(f,'load_manifest',return_value=m):
            with self.assertRaisesRegex(ValueError,'ID selection/calibration'):
                f.read_final(path,new,current=IDENTITY)

    def test_fit_support_unchanged_vs_metric_support(self):
        import pandas as pd
        path,digest,m,final=self.fixture_final()
        with patch.object(f,'load_manifest',return_value=m):
            f.read_final(path,digest,current=IDENTITY)
        table=pd.read_csv(path.parent/'calibration_metrics.csv')
        r=table[(table.split=='calibration') & (table.model=='cnn_grud') & (table.level=='overall')].iloc[0]
        self.assertEqual(int(r.n_valid),16) # 17 dichiarati, 1 fuori soglia
        ck=torch.load(path.parent/'cnn_grud_calibrated.pt',weights_only=True)
        self.assertEqual(ck['calibration']['n_valid'],[6,5,6]) # fit originale, non filtro E.3.2
        ens_cal=json.loads((path.parent/'ensemble_calibration.json').read_text())
        self.assertEqual(ens_cal['n_valid'],[6,5,6])
        bank=json.loads((path.parent/'ridge_calibration.json').read_text())
        self.assertEqual(bank['counts'][0][0],2) # include il target fuori soglia
        self.assertEqual(bank['counts'][0][1],1)
        self.assertEqual(bank['counts'][1][1],2)

    def test_legacy_freezes_readonly_never_operational(self):
        path,digest,m,final=self.fixture_final(legacy=True)
        sp=Path(final['selection_path']);sd=final['selection_sha256']
        before={str(p):sha256(p) for p in self.root.rglob('*') if p.is_file()}
        self.assertNotEqual(final['manifest_sha256'], f.MANIFEST_SHA256)
        with patch.object(f,'load_manifest',side_effect=AssertionError('Consultato il manifest corrente')), \
             patch('torch.load',side_effect=AssertionError('Deserializzato un checkpoint storico')):
            f.inspect_legacy_selection(sp,sd)
            f.inspect_legacy_final(path,digest)
        with self.assertRaises(ValueError):f.read_selection(sp,sd,current=IDENTITY)
        with self.assertRaises(ValueError):f.read_final(path,digest,current=IDENTITY)
        with patch.object(cli,'internal_datasets') as data,patch.object(cli,'load_endpoints') as loader:
            with self.assertRaises(ValueError):cli.calibrate(sp,sd,self.root/'unused')
            with self.assertRaises(ValueError):cli.evaluate_official(path,digest,execute=True)
            with self.assertRaises(ValueError):cli.predict_hidden(path,digest,self.root/'unused-data',self.root/'unused',execute=True)
            data.assert_not_called();loader.assert_not_called()
        after={str(p):sha256(p) for p in self.root.rglob('*') if p.is_file()}
        self.assertEqual(before,after)
        self.assertFalse((self.root/'unused').exists())

    def test_legacy_inspection_accepts_relocated_frozen_copies(self):
        path, digest, _, old = self.fixture_final(legacy=True)
        selection = Path(old['selection_path'])
        moved = selection.parent.rename(self.root / 'archived-selection') / 'selection.json'
        relocated = path.parent.rename(self.root / 'archived-final') / 'final.json'
        f.inspect_legacy_final(relocated, digest, selection_path=moved)
        (moved.parent / 'split_manifest.json').write_text('{}', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'artefatti congelati'):
            f.inspect_legacy_final(relocated, digest, selection_path=moved)

    def test_legacy_flag_only_on_inspection(self):
        args=final_cli.parse_args(['check-selection','--manifest','x','--sha256','y','--legacy-readonly'])
        self.assertTrue(args.legacy_readonly)
        for command,extra in (('calibrate',['--run-dir','x']),('evaluate',['--execute-official']),
                              ('predict-hidden',['--data-dir','x','--run-dir','y','--execute-hidden'])):
            with self.assertRaises(SystemExit):
                final_cli.parse_args([command,'--manifest','x','--sha256','y','--legacy-readonly',*extra])

    def test_legacy_gates_remain_closed(self):
        from types import SimpleNamespace
        from src.protocol.experiment_manifest import guard_stage,guard_calibration_stage
        with self.assertRaises(ValueError):guard_stage(SimpleNamespace(official_final=True,split='val_id'))
        with self.assertRaises(ValueError):guard_calibration_stage(dict(debug=False,args={}))


if __name__=='__main__':unittest.main()