"""Test di ricette, replay della campagna e gate; nessun dataset ufficiale."""
from copy import deepcopy
import math
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from Modelli import campaign_design as d
from Modelli import final_protocol as f
from Modelli.pipeline import write_json, read_json, sha256
import run_campaign as runner
from scripts import run_m5


class TestCampaignP57(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name).resolve()
        self.p=runner.plan();self.c=dict(debug=False,batch=256,val_batch=128,device='cpu',identity={'fixture':True})

    def record(self,r,ws,wt=None,params=100,seconds=1.):
        return dict(recipe=r,run_dir=str(self.root/r['stage']/r['id']),wis_val=ws,
                    n_trainable_parameters=params,train_seconds=seconds)

    def previous(self):
        prev={'M0':[]}
        prev['M1']=[self.record(r,v) for r,v in zip(d.stage_recipes(self.p,'M1',prev),(.10,.12,.09,.11))]
        prev['M2']=[self.record(r,v) for r,v in zip(d.stage_recipes(self.p,'M2',prev),(.095,.12,.088,.087))]
        prev['M3']=[self.record(r,.08 if r['id'].endswith('H2') else .09) for r in d.stage_recipes(self.p,'M3',prev)]
        prev['M4']=[self.record(r,.08) for r in d.stage_recipes(self.p,'M4',prev)]
        return prev

    def test_plan_and_budget(self):
        self.assertEqual(self.p['budget']['general_runs_max'],18)
        self.assertEqual(sum(s['max_runs']*s['epochs'] for s in self.p['stages'][1:5]),264)
        self.assertEqual(math.ceil(self.p['common']['train_windows']/256)*264,self.p['budget']['general_steps_max']['256'])
        self.assertEqual(math.ceil(self.p['common']['train_windows']/128)*264,self.p['budget']['general_steps_max']['128'])
        r=d.stage_recipes(self.p,'M0',{})
        self.assertTrue(all(x['limit']==2048 and x['fixed_budget'] for x in r))
        self.assertTrue(all(x['limit']==128 for x in d.stage_recipes(self.p,'M0',{},smoke=True)))

    def test_stage_dependencies_and_smoke(self):
        with self.assertRaises(ValueError):d.stage_recipes(self.p,'M2',{'M0':[]})
        with self.assertRaises(ValueError):d.stage_recipes(self.p,'M1',{'M0':[]},smoke=True)
        with self.assertRaises(ValueError):d.stage_recipes(self.p,'M5',{})

    def test_ablation_parent_and_threshold(self):
        prev=self.previous();r=prev['M2']
        self.assertEqual([x['recipe']['ref'] for x in r],['C','T','G','G'])
        self.assertEqual([x['recipe']['id'] for x in d.promote_m2(self.p,prev)],['A4','A1'])
        self.assertFalse(d.passes({'wis_val':.103},{'wis_val':.1},.01,.02))
        self.assertFalse(d.passes({'wis_val':.0995},{'wis_val':.1},.01,.02))  # guadagno < 1%
        self.assertTrue(d.passes({'wis_val':.098},{'wis_val':.1},.01,.02))
        self.assertFalse(d.passes({'wis_val':.05},{'wis_val':0.},.01,.02))

    def test_m3_m4_recipes(self):
        prev=self.previous();m3=[r['recipe'] for r in prev['M3']];m4=[r['recipe'] for r in prev['M4']]
        self.assertEqual(len(m3),6);self.assertEqual(len(m4),4)
        for ref in ('C','G'):
            h=[r for r in m3 if r['ref']==ref];self.assertEqual([r['lr'] for r in h],[.001,.0005,.001])
            self.assertEqual(len({r['ablation'] for r in h}),1);self.assertLess(h[2]['hidden'],h[0]['hidden'])
        for r in m4:
            parent=next(x for x in m3 if x['id']==r['parent_id'])
            self.assertEqual(r['seed'],int(r['id'][-2:]));self.assertIn(r['seed'],(43,44))
            self.assertEqual(r['ablation'],parent['ablation']);self.assertEqual(r['lr'],parent['lr'])
        self.assertTrue(all(r['baselines'] for r in m3));self.assertFalse(any(r['baselines'] for r in m4))

    def test_multiseed_tie_band(self):
        prev=self.previous()
        for r in prev['M3']+prev['M4']:
            if r['recipe']['ref']=='G':r['n_trainable_parameters']=10
        final,stats,recommended=d.finalist_statistics(self.p,prev)
        self.assertEqual(recommended,'gru_compact');self.assertEqual(set(final),{'cnn_grud','gru_compact'})
        self.assertTrue(all(set(r)=={'42','43','44'} for r in final.values()))
        for r in prev['M3']+prev['M4']:
            if r['recipe']['ref']=='G':r.update(wis_val=.0815)  # fuori dalla banda di parita' dell'1%
        self.assertEqual(d.finalist_statistics(self.p,prev)[2],'cnn_grud')
        prev['M4'].pop()
        with self.assertRaises(ValueError):d.finalist_statistics(self.p,prev)

    def test_command_explicit_and_no_official(self):
        r=d.stage_recipes(self.p,'M0',{})[0];cmd=d.training_command('python',r,self.c,'scaler.json','run')
        for item in ('--fixed-manifest','--fixed-budget','--ablation','--seed','--limit','--wd','--device'):
            self.assertIn(item,cmd)
        self.assertNotIn('--official-final',cmd);self.assertNotIn('--split',cmd);self.assertNotIn('--data-dir',cmd)
        self.assertEqual(cmd[cmd.index('--limit')+1],'2048')

    def fixture_history(self,fixed=True):
        recipe=d.ref_recipe(self.p,'M1' if fixed else 'M3','C');c=dict(self.c,batch=8)
        roles={'fit':{'n_windows':16}};pops={s:{'valid':np.ones((2,3,3),bool)} for s in runner.INTERNAL}
        history=[];opt=torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))],lr=.001)
        sch=None if fixed else torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=.5,patience=2)
        for i in range(1,9 if fixed else 7):
            v=.1+i*.01;lr_used=opt.param_groups[0]['lr']
            if sch:sch.step(v)
            history.append(dict(epoch=i,train=dict(loss=.2,n_valid=144,optimizer_steps=2,skipped_batches=0,seconds=.1),
                           validation={s:dict(loss=v,n_valid=18,optimizer_steps=0,skipped_batches=0,seconds=.1) for s in runner.INTERNAL},
                           selection_reduction='equal',selection_loss=v,lr_used=lr_used,lr=opt.param_groups[0]['lr'],fixed_budget=fixed,
                           n_parameters=10,n_trainable_parameters=10))
        ck={'epoch':1,'validation':history[0]};return ck,history,recipe,c,roles,pops,10,10

    def test_history_fixed(self):
        args=self.fixture_history();self.assertEqual(runner.verify_history(*args)['steps'],16)
        bad=list(args);bad[1]=bad[1][:-1]
        with self.assertRaises(ValueError):runner.verify_history(*bad)

    def test_history_earlystop_scheduler(self):
        args=self.fixture_history(False);self.assertEqual(runner.verify_history(*args)['epochs'],6)
        bad=deepcopy(args);bad[1][4]['lr_used']=.1
        with self.assertRaises(ValueError):runner.verify_history(*bad)
        bad=deepcopy(args);bad[1][1]['train']['optimizer_steps']=1
        with self.assertRaises(ValueError):runner.verify_history(*bad)

    def test_history_wrong_best(self):
        args=self.fixture_history();bad=deepcopy(args);bad[0]['epoch']=2
        with self.assertRaises(ValueError):runner.verify_history(*bad)

    def test_metadata_subset(self):
        from scripts.build_experiment_manifest import describe
        manifest=f.load_manifest();rows=[]
        # Piccola fixture, partizioni compatibili con le funzioni reali di metadata.
        for role,area,part in [('fit','a','fit'),('selection','b','selection'),('calibration','c','calibration')]:
            rs=[dict(part=part,area=area,climate='Csa',csv='csv',pos=f'{area}.npz:{i}') for i in range(16)]
            manifest['partitions'][role]=describe(rs);rows+=rs
        manifest['metadata_sha256']='fixture'
        with patch('scripts.build_experiment_manifest.rows',return_value=(rows,'assign','fit','fixture')):
            actual,fit=runner.expected_metadata(manifest,8)
        self.assertEqual(len(fit),8);self.assertEqual(actual['selection']['n_windows'],2)
        self.assertEqual(actual['calibration']['areas'],['c']);self.assertEqual(actual['fit']['ids_sha256'],describe(fit)['ids_sha256'])
        with patch('scripts.build_experiment_manifest.rows',return_value=(rows,'assign','fit','tampered')):
            with self.assertRaises(ValueError):runner.expected_metadata(manifest,8)

    def test_retry_immutable_and_lock(self):
        r=d.stage_recipes(self.p,'M0',{})[0];ev=SimpleNamespace(c=self.c)
        def fake_child(cmd,**kwargs):
            path=Path(cmd[cmd.index('--run-dir')+1]);path.mkdir();write_json(path/'proof.json',{'ok':True})
        def verify(folder,r,e):return {'run_dir':str(folder)},f.pin_external([folder/'proof.json'])
        with patch.object(f,'protocol_identity',return_value=self.c['identity']):
            with patch.object(runner.subprocess,'run',side_effect=subprocess.CalledProcessError(1,['fixture'])):
                with self.assertRaises(subprocess.CalledProcessError):runner.run_attempt(self.root,r,ev,execute=True,verifier=verify)
            with self.assertRaisesRegex(ValueError,'retry|Retry'):runner.run_attempt(self.root,r,ev,execute=True,verifier=verify)
            with patch.object(runner.subprocess,'run',side_effect=fake_child):
                result,_=runner.run_attempt(self.root,r,ev,execute=True,retry_reason='fixture: crash',verifier=verify)
            self.assertIn('attempt_002',result['run_dir']);self.assertEqual(runner.run_attempt(self.root,r,ev,verifier=verify)[0],result)
            write_json(Path(result['run_dir'])/'proof.json',{'ok':False})
            with self.assertRaises(ValueError):runner.run_attempt(self.root,r,ev,verifier=verify)
        with runner.exclusive(self.root):
            with self.assertRaises(ValueError):
                with runner.exclusive(self.root):pass
        self.assertFalse((self.root/'.campaign.lock').exists())

    def test_m5_support_and_subset(self):
        rows=[dict(climate=cl,area=f'a{i%4}',csv=f'c{i}',pos=f'{cl}:{i}') for cl in ('Csa','Dfb') for i in range(600)]
        pops={s:dict(climate=np.array(['Csa','Dfb']),ids=np.array(['a','b']),valid=np.ones((2,3,3),bool),provenance={'split':s,'n_windows':2}) for s in runner.INTERNAL}
        eligible=run_m5.m5_eligible(rows,pops,self.p);self.assertEqual(eligible['Csa']['fit'],600)
        self.assertEqual(run_m5.subset_population(pops['train_val'],'Csa',True)['ids'].tolist(),['a'])
        with self.assertRaises(ValueError):run_m5.m5_eligible(rows[:600],pops,self.p)

    def test_smoke_never_freeze(self):
        path=self.root/runner.SUMMARY;write_json(path,{'fixture':True})
        with patch.object(runner,'open_campaign',return_value=(dict(self.c,debug=True),self.p)):
            with self.assertRaisesRegex(ValueError,'Debug'):runner.verify_completed_campaign(path)

    def test_full_campaign_replay_and_tamper(self):
        """20 child neurali + Ridge finti; vere ricette, registro, tabelle, replay e summary."""
        n=6; y=np.full((n,3,3),.4);valid=np.ones_like(y,bool);last=np.full((n,3),.3)
        pops={s:dict(y=y,valid=valid,last=last,area=np.array(['a','a','b','b','c','c']),climate=np.array(['Csa']*n),
                     days=np.tile([5,10,20],(n,1))) for s in runner.INTERNAL}
        ev=SimpleNamespace(c=self.c,populations=lambda limit:({},pops,{},[]))
        write_json(self.root/'campaign.json',self.c);write_json(self.root/'scaler.json',{})
        def child(cmd,**kwargs):
            folder=Path(cmd[cmd.index('--run-dir')+1]);folder.mkdir();write_json(folder/'child.json',{'cmd':cmd})
            name=cmd[cmd.index('--model')+1] if '--model' in cmd else None
            names=[name] if name else list(runner.RIDGE_NAMES)
            if '--baselines' in cmd:
                names+=['persistence','persistence_prob'];write_json(folder/'persistence_prob.json',{'fixed':True})
            for m in names:
                point=m in f.POINT_ONLY;med=.3 if point else .38
                pred=np.broadcast_to(np.array([med,med,med] if point else [med-.1,med,med+.1]),(n,3,3,3)).copy()
                for s in runner.INTERNAL:np.savez_compressed(folder/f'{m}_{s}_predictions.npz',y_pred=pred)
        def neural(folder,r,e):
            v={'C':.10,'T':.12,'G':.09,'M':.11}[r['ref']];v-=.005 if r['ablation']!='none' else 0
            v+=.001 if r['id'].endswith('H3') else 0
            result=self.record(r,v);result['run_dir']=str(folder)
            result.update(epochs=r['epochs'],steps=r['epochs']*158,validation_seconds=1.,best_epoch=1,n_parameters=100,mae_val=v)
            return result,f.pin_external(folder.iterdir())
        def ridge(folder,limit,e):return dict(run_dir=str(folder),limit=limit),f.pin_external(folder.iterdir())
        with patch.object(f,'protocol_identity',return_value=self.c['identity']),patch.object(runner,'open_campaign',return_value=(self.c,self.p)),patch.object(runner,'Evidence',return_value=ev),patch.object(runner,'verify_neural',side_effect=neural),patch.object(runner,'verify_ridge_run',side_effect=ridge),patch.object(runner.subprocess,'run',side_effect=child) as sp:
            for stage in d.STAGES:
                prev,states=runner.walk(self.root,self.c,self.p,ev,execute_stage=stage)
            self.assertEqual(sp.call_count,23)
            summary=runner.complete(self.root,self.c,self.p,ev,prev,states,write=True)
            self.assertEqual(summary['scientific_runs'],18);self.assertEqual(summary['scientific_epochs'],264);self.assertEqual(summary['scientific_steps'],264*158)
            self.assertEqual(runner.verify_completed_campaign(self.root/runner.SUMMARY),summary)
            self.assertEqual(sp.call_count,23)
            path=self.root/runner.SUMMARY;bad=dict(summary,scientific_runs=17);write_json(path,bad)
            with self.assertRaises(ValueError):runner.verify_completed_campaign(path)
            write_json(path,summary)
            table=self.root/'selection_comparison.csv';table.write_text('altered')
            with self.assertRaises(ValueError):runner.verify_completed_campaign(path)


if __name__=='__main__':unittest.main()
