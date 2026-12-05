"""Regressioni P.5.6: fixture sintetiche, nessun accesso a DATA ufficiale."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from Modelli import final_protocol as f
from Modelli.calibration import fit_interval_scale, scale_intervals, SCHEME, NOMINAL
from src.config import TARGET_NAMES, QUANTILES
from Modelli.experiment_manifest import MANIFEST_PATH
from Modelli.pipeline import write_json, sha256
from scripts import final_protocol as cli
from src.Eval.ridge import hash_ids

IDENTITY={'code_sha256':'a'*64,'protocol_sha256':'b'*64,'plan_sha256':sha256(f.PLAN),'commit':'x'}


def checkpoint(manifest,model='cnn_grud',seed=42,debug=False):
    args=dict(model=model,limit=128 if debug else 0,seed=seed,fixed_manifest=True,manifest_sha256=f.MANIFEST_SHA256,
              subset_seed=f.SUBSET_SEED,calibration_fraction=0,epochs=20,patience=5,lr_patience=2,lr_factor=.5,
              fixed_budget=False,val_reduction='equal',lr=.001,wd=.0001,dropout=.1,batch=256,val_batch=128,
              num_workers=0,device='cpu',ablation='none',hidden=128,channels=64,kernel=5)
    if model=='gru_compact':args.update(hidden=64);args.pop('channels');args.pop('kernel')
    return dict(name=model,debug=debug,args=args,code={'code_sha256':IDENTITY['code_sha256']},scaler={'example':'stats'},
                provenance=dict(train=f.expected_provenance(manifest,'fit'),
                  validation={f'train_val_{s}':f.expected_provenance(manifest,'selection_'+s) for s in ('s','t')},
                  calibration_reserved={f'train_val_{s}':f.expected_provenance(manifest,'calibration_'+s) for s in ('s','t')},
                  experiment_manifest=dict(sha256=f.MANIFEST_SHA256,subset_seed=f.SUBSET_SEED)),calibration=None,
                model={'weight':torch.tensor([1.,2.])})


class TestFinalProtocolP56(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name).resolve()
        self.manifest=f.load_manifest()

    def test_endpoints_fixed(self):
        self.assertEqual(len(f.expected_endpoints(['cnn_grud','gru_compact'])),10)
        self.assertEqual(f.expected_endpoints(['gru_compact','cnn_grud']),f.expected_endpoints(['cnn_grud','gru_compact']))
        with self.assertRaises(ValueError):f.expected_endpoints(['cnn_grud','cnn_grud'])

    def test_debug_rejected(self):
        with self.assertRaisesRegex(ValueError,'debug'):
            f.validate_full_checkpoint(checkpoint(self.manifest,debug=True),self.manifest,IDENTITY,{'example':'stats'},'cnn_grud',42,256,'cpu')

    def test_full_checkpoint_provenance_and_seed(self):
        ck=checkpoint(self.manifest)
        f.validate_full_checkpoint(ck,self.manifest,IDENTITY,ck['scaler'],'cnn_grud',42,256,'cpu')
        for key in ('train','validation','calibration_reserved'):
            bad=deepcopy(ck);bad['provenance'][key]={}
            with self.assertRaises(ValueError):f.validate_full_checkpoint(bad,self.manifest,IDENTITY,ck['scaler'],'cnn_grud',42,256,'cpu')
        with self.assertRaises(ValueError):f.validate_full_checkpoint(ck,self.manifest,IDENTITY,ck['scaler'],'cnn_grud',43,256,'cpu')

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
            v={f'train_val_{s}':dict(loss=.1+i*.01,optimizer_steps=0,skipped_batches=0,n_valid=9*p['selection_'+s]['n_windows']) for s in ('s','t')}
            history.append(dict(epoch=i,train=dict(loss=.2,optimizer_steps=319,skipped_batches=0,n_valid=9*p['fit']['n_windows']),
                        validation=v,selection_reduction='equal',selection_loss=.1+i*.01,lr_used=.001,lr=.001,fixed_budget=False))
        ck.update(epoch=1,validation=history[0]);f.validate_history(ck,history,self.manifest,256)
        with self.assertRaises(ValueError):f.validate_history(ck,history[:2],self.manifest,256)
        bad=deepcopy(history);bad[1]['train']['optimizer_steps']=318
        with self.assertRaises(ValueError):f.validate_history(ck,bad,self.manifest,256)

    def approval(self):
        evidence=self.root/'evidence.json';write_json(evidence,{'ok':True})
        c=dict(schema=f.CAMPAIGN_SCHEMA,status='completed_internal',scope='internal_only',debug=False,
               manifest_sha256=f.MANIFEST_SHA256,identity=IDENTITY,device='cpu',batch=256,val_batch=128,
               completed_stages=['M0','M1','M2','M3','M4'],scientific_runs=17,scientific_epochs=200,scientific_steps=63800,
               finalists={m:{s:'/not-used/'+m+s for s in f.SEEDS} for m in ('cnn_grud','gru_compact')},
               inputs=f.pin_external([evidence]))
        cp=self.root/'summary.json';write_json(cp,c)
        a=dict(schema=f.APPROVAL_SCHEMA,decision='approve_selection_freeze',approved_by=['A','B','C'],approved_on='fixture',
               selection_reason='fixture',conventions=f.CONVENTIONS,conventions_confirmed=True,
               campaign_summary=str(cp),campaign_summary_sha256=sha256(cp),designated_endpoint='cnn_grud_calibrated')
        ap=self.root/'approval.json';write_json(ap,a);return ap,a,cp,c

    def test_approval_and_summary_gates(self):
        ap,a,cp,c=self.approval();f.read_approval(ap,IDENTITY)
        for key,val in [('approved_by',['A']),('conventions_confirmed',False),('designated_endpoint','tft_calibrated')]:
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

    def fixture_final(self):
        """Manifest di popolazione ridotto solo nella fixture; SHA del file reale resta verificato."""
        sp=self.root/'selection';sp.mkdir();fp=self.root/'final';fp.mkdir()
        m=deepcopy(self.manifest);families=['cnn_grud','gru_compact'];roles=('calibration_s','calibration_t');arrays={}
        for i,r in enumerate(roles):
            ids=np.array([r+'1',r+'2']);y=np.full((2,3,3),.4+i*.1,dtype=np.float32)
            valid=np.ones(y.shape,bool);last=np.full((2,3),.3,dtype=np.float32)
            m['partitions'][r].update(n_windows=2,ids_sha256=hash_ids(ids))
            for k,v in dict(ids=ids,y=y,valid=valid,last=last).items():arrays[r+'__'+k]=v
        for name in ('approval.json','campaign_summary.json','scaler.json','ridge.json','persistence_prob.json'):
            write_json(sp/name,{'fixture':True})
        shutil.copyfile(MANIFEST_PATH,sp/'split_manifest.json');shutil.copyfile(f.PLAN,sp/'experiment_plan.json')
        for model in families:torch.save(checkpoint(m,model),sp/(model+'.pt'))
        s=dict(schema=f.SELECTION_SCHEMA,scope='internal_only',debug=False,identity=IDENTITY,manifest_sha256=f.MANIFEST_SHA256,
               finalists={model:{} for model in families},device='cpu',val_batch=128,designated_endpoint='cnn_grud_calibrated',
               endpoints=f.expected_endpoints(families),conventions=f.CONVENTIONS,source_evidence=f.pin_external([sp/'approval.json']),artifacts=f.pin_local(sp,[p.name for p in sp.iterdir()]))
        write_json(sp/'selection.json',s);sd=sha256(sp/'selection.json')
        join=lambda k:np.concatenate([arrays[r+'__'+k] for r in roles])
        for model in families:
            for r in roles:
                y=arrays[r+'__y'];pred=np.stack([y-.2,y+.05,y+.2],axis=-1).astype(np.float32);arrays[r+'__'+model]=pred
            pred=join(model);factors,counts=fit_interval_scale(dict(y_pred=pred,y_true=join('y'),target_valid=join('valid')))
            ck=torch.load(sp/(model+'.pt'),weights_only=True);ck['calibration']=dict(parent_sha256=sha256(sp/(model+'.pt')),
                        selection_freeze_sha256=sd,factors=factors,n_valid=counts,fit=ck['provenance']['calibration_reserved'],
                        scheme=SCHEME,nominal=NOMINAL,scale='raw',target_names=list(TARGET_NAMES),quantiles=list(QUANTILES))
            torch.save(ck,fp/(model+'_calibrated.pt'))
            for r in roles:arrays[r+'__'+model+'_calibrated']=scale_intervals(torch.as_tensor(arrays[r+'__'+model]),factors).numpy()
        for r in roles:arrays[r+'__ridge_history_point']=np.repeat(np.full((*arrays[r+'__y'].shape,1),.3,dtype=np.float64),3,axis=-1)
        bank=f.ridge_calibration_bank(dict(y=join('y'),valid=join('valid'),last=join('last')),join('ridge_history_point')[...,1],
                fit={f'train_val_{r[-1]}':f.expected_provenance(m,r) for r in roles},parent_digest=sha256(sp/'ridge.json'),selection_digest=sd)
        write_json(fp/'ridge_calibration.json',bank);np.savez_compressed(fp/'calibration_predictions.npz',**arrays)
        (fp/'calibration_metrics.csv').write_text('fixture\n',encoding='utf-8')
        write_json(sp/'calibration_started.json',dict(selection_sha256=sd,calibration_dir=str(fp)))
        final=dict(schema=f.FINAL_SCHEMA,scope='official_frozen',debug=False,identity=IDENTITY,manifest_sha256=f.MANIFEST_SHA256,
                   selection_path=str(sp/'selection.json'),selection_sha256=sd,endpoints=s['endpoints'],designated_endpoint=s['designated_endpoint'],
                   splits=list(f.OFFICIAL),device='cpu',val_batch=128,artifacts=f.pin_local(fp,[p.name for p in fp.iterdir()]))
        write_json(fp/'final.json',final);fd=sha256(fp/'final.json');write_json(fp/'session.json',dict(status='completed',final_sha256=fd,selection_sha256=sd))
        return fp/'final.json',fd,m,final

    def test_synthetic_double_freeze_and_recompute(self):
        path,digest,m,final=self.fixture_final()
        with patch.object(f,'load_manifest',return_value=m):
            f.read_final(path,digest,current=IDENTITY)
        # Changing a calibrated factor and updating its file SHA still fails the independent recomputation.
        ckpath=path.parent/'cnn_grud_calibrated.pt';ck=torch.load(ckpath,weights_only=True);ck['calibration']['factors'][0]+=1.;torch.save(ck,ckpath)
        final['artifacts'][ckpath.name]=sha256(ckpath);write_json(path,final);new=sha256(path)
        write_json(path.parent/'session.json',dict(status='completed',final_sha256=new,selection_sha256=final['selection_sha256']))
        with patch.object(f,'load_manifest',return_value=m):
            with self.assertRaisesRegex(ValueError,'Fattori non riproducibili'):f.read_final(path,new,current=IDENTITY)

    def test_failed_calibration_and_endpoint_changes_rejected(self):
        path,digest,m,final=self.fixture_final()
        write_json(path.parent/'session.json',dict(status='failed',final_sha256=digest,selection_sha256=final['selection_sha256']))
        with self.assertRaises(ValueError):f.read_final(path,digest,current=IDENTITY)
        final['endpoints'].append('other');write_json(path,final);new=sha256(path)
        write_json(path.parent/'session.json',dict(status='completed',final_sha256=new,selection_sha256=final['selection_sha256']))
        with self.assertRaises(ValueError):f.read_final(path,new,current=IDENTITY)

    def test_official_gate_before_access(self):
        with patch.object(f,'read_final',side_effect=ValueError('bad freeze')) as guard,patch.object(cli,'load_endpoints') as loader:
            with self.assertRaises(ValueError):cli.evaluate_official('bad','0'*64)
            guard.assert_not_called();loader.assert_not_called()
            with self.assertRaisesRegex(ValueError,'bad freeze'):cli.evaluate_official('bad','0'*64,execute=True)
            guard.assert_called_once();loader.assert_not_called()

    def test_simulated_official_report_path(self):
        import pandas as pd
        path,digest,m,final=self.fixture_final()
        original=f.read_final
        families=final['endpoints']
        def make_pop(split):
            y=np.full((2,3,3),.4,dtype=np.float32)
            return dict(ids=np.array([split+'1',split+'2']),y=y,valid=np.ones(y.shape,bool),
                        last=np.full((2,3),.3,dtype=np.float32),area=np.array(['a','b']),climate=np.array(['Csa','Csa']),
                        climate_idx=np.array([1,1]),days=np.array([[5,10,20],[5,10,25]]),provenance={'split':split,'n_windows':2})
        class FixtureDataset:
            def __init__(self,split,**kw):self.split=split
            def __len__(self):return 2
        def predictions(ds,pop,*args):
            result={}
            for name in families:
                y=pop['y']+.03
                result[name]=np.stack([y,y,y],axis=-1) if name in f.POINT_ONLY else np.stack([y-.1,y,y+.1],axis=-1)
            return result
        def checked(p,d):return original(p,d,current=IDENTITY)
        with patch.object(f,'load_manifest',return_value=m),patch.object(f,'read_final',side_effect=checked), \
             patch.object(f,'OFFICIAL_COUNTS',{s:2 for s in f.OFFICIAL}),patch.object(cli,'load_manifest',return_value=m), \
             patch.object(cli,'verify_metadata_snapshot'),patch.object(cli,'load_endpoints',return_value=(None,'cpu',{},None,None)), \
             patch('src.Prep.dataset.GreenEarthNetDataset',FixtureDataset),patch.object(cli,'population',side_effect=lambda ds,_:make_pop(ds.split)), \
             patch.object(cli,'final_predictions',side_effect=predictions):
            out=cli.evaluate_official(path,digest,execute=True)
            rows=pd.read_csv(out/'comparison.csv')
            self.assertEqual(len(rows),30)
            self.assertTrue(rows[rows.kind=='point_only'].wis.isna().all())
            self.assertEqual(len(list(out.glob('*_predictions.npz'))),30)
            self.assertEqual(json.loads((out/'session.json').read_text())['status'],'completed')
            with self.assertRaises(ValueError):cli.evaluate_official(path,digest,execute=True,retry_reason='retry')

    def test_retry_technical_only(self):
        p=cli.official_dir(self.root,'hash',None);write_json(p/'session.json',dict(status='failed',final_sha256='hash'))
        with self.assertRaises(ValueError):cli.official_dir(self.root,'hash',None)
        with self.assertRaises(ValueError):cli.official_dir(self.root,'other','technical')
        q=cli.official_dir(self.root,'hash','technical');write_json(q/'session.json',dict(status='completed',final_sha256='hash'))
        with self.assertRaises(ValueError):cli.official_dir(self.root,'hash','technical')

    def test_legacy_gates_remain_closed(self):
        from types import SimpleNamespace
        from Modelli.experiment_manifest import guard_stage,guard_calibration_stage
        with self.assertRaises(ValueError):guard_stage(SimpleNamespace(official_final=True,split='val_id'))
        with self.assertRaises(ValueError):guard_calibration_stage(dict(debug=False,args={}))


if __name__=='__main__':unittest.main()
