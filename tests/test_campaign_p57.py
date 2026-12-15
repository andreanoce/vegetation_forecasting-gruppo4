"""Test di ricette, replay della campagna e gate; nessun dataset ufficiale."""
from copy import deepcopy
import math
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.protocol import campaign_design as d
from src.protocol import campaign_gates as gates
from src.protocol import session_recovery as recovery
from src.protocol import final_protocol as f
from src.protocol import experiment_manifest as manifest_module
from src.modeling import training
from src.preprocessing.contracts import supervised_mask
from src.core import identity
from src.scripts.pipeline import write_json, read_json, sha256
from src.protocol import campaign as runner
from src.scripts import run_m5


class TestCampaignP57(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name).resolve()
        self.p=runner.plan();self.c=dict(debug=False,batch=256,val_batch=128,device='cpu',identity={'fixture':True})

    def record(self,r,ws,wt=None,params=100,seconds=1.):
        return dict(recipe=r,run_dir=str(self.root/r['stage']/r['id']),wis_val=ws,
                    n_trainable_parameters=params,train_seconds=seconds)

    def previous(self):
        prev={'M0':[]}
        prev['M1']=[self.record(r,v) for r,v in zip(d.stage_recipes(self.p,'M1',prev),(.10,.12,.09,.11,.13))]
        prev['M2']=[self.record(r,v) for r,v in zip(d.stage_recipes(self.p,'M2',prev),(.095,.12,.088,.087,.105))]
        prev['M3']=[self.record(r,.08 if r['id'].endswith('H2') else .09) for r in d.stage_recipes(self.p,'M3',prev)]
        prev['M4']=[self.record(r,.08) for r in d.stage_recipes(self.p,'M4',prev)]
        return prev

    def test_plan_and_budget(self):
        self.assertEqual(self.p['budget']['general_runs_max'],20)
        self.assertEqual(sum(s['max_runs']*s['epochs'] for s in self.p['stages'][1:5]),280)
        self.assertEqual(math.ceil(self.p['common']['train_windows']/256)*280,self.p['budget']['general_steps_max']['256'])
        self.assertEqual(math.ceil(self.p['common']['train_windows']/128)*280,self.p['budget']['general_steps_max']['128'])
        r=d.stage_recipes(self.p,'M0',{})
        self.assertTrue(all(x['limit']==2048 and x['fixed_budget'] for x in r))
        self.assertTrue(all(x['limit']==128 for x in d.stage_recipes(self.p,'M0',{},smoke=True)))

    def test_stage_dependencies_and_smoke(self):
        with self.assertRaises(ValueError):d.stage_recipes(self.p,'M2',{'M0':[]})
        with self.assertRaises(ValueError):d.stage_recipes(self.p,'M1',{'M0':[]},smoke=True)
        with self.assertRaises(ValueError):d.stage_recipes(self.p,'M5',{})

    def test_ablation_parent_and_threshold(self):
        prev=self.previous();r=prev['M2']
        self.assertEqual([x['recipe']['ref'] for x in r],['C','T','G','G','D'])
        self.assertEqual(r[-1]['recipe']['ablation'],'contrastive_aux')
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

    def test_plan_rejects_tampering_and_inconsistent_fit(self):
        manifest = manifest_module.load_manifest()
        self.assertEqual(self.p["common"]["scaler_fit_id_sha256"], manifest["scaler_fit_id_sha256"])
        path = self.root / "plan.json"
        bad_plan = deepcopy(self.p)
        bad_plan["common"]["scaler_fit_id_sha256"] = "0" * 64
        write_json(path, bad_plan)
        with patch.object(manifest_module, "PLAN_PATH", path):
            with self.assertRaisesRegex(ValueError, "amendment"):
                runner.plan()
            with patch.object(manifest_module, "PLAN_SHA256", sha256(path)):
                with self.assertRaisesRegex(ValueError, "scaler fit-only"):
                    runner.plan()

    def test_common_identity_covers_entrypoints_and_configuration(self):
        files = (
            "src/config.py", "src/core/artifacts.py", "src/preprocessing/batch_validation.py",
            "src/modeling/training.py", "src/scripts/run_ridge.py", "src/evaluation/ridge_runner.py",
            "configs/experiment_plan.json", "configs/split_manifest.json",
            "configs/train_tiles_crop60.txt", "src/core/main_interattivo.py", "src/core/run_campaign.py",
            "requirements.txt",
        )
        for name in files:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"base")
        with (patch("src.config.PROJECT_ROOT", self.root),
              patch.object(identity.subprocess, "check_output", return_value=""),
              patch.object(f, "PROJECT_ROOT", self.root),
              patch.object(f, "PLAN", self.root / "configs/experiment_plan.json")):
            base = f.protocol_identity(clean=False)
            self.assertIs(training.code_identity, identity.code_identity)
            self.assertEqual(training.code_identity()["code_sha256"], base["code_sha256"])
            for name in files:
                with self.subTest(path=name):
                    path = self.root / name
                    path.write_bytes(b"modificato")
                    current = f.protocol_identity(clean=False)
                    self.assertNotEqual(base["protocol_sha256"], current["protocol_sha256"])
                    if name == "requirements.txt":
                        self.assertEqual(base["code_sha256"], current["code_sha256"])
                    else:
                        self.assertNotEqual(base["code_sha256"], current["code_sha256"])
                    path.write_bytes(b"base")
            self.assertEqual(f.protocol_identity(clean=False), base)

    def test_fit_history_rejects_partial_support_allowed_by_mask(self):
        ck, history, recipe, campaign, roles, pops, nparams, nactive = self.fixture_history()
        targets = torch.zeros((roles["fit"]["n_windows"], 3, 3))
        valid = torch.ones_like(targets, dtype=torch.bool)
        valid[0, 0, 0] = False
        batch = {"target_norm": targets, "target_valid": valid,
                 "has_target": torch.ones(len(targets), dtype=torch.bool)}
        history[0]["train"]["n_valid"] = int(supervised_mask(batch).sum().item())
        with self.assertRaisesRegex(ValueError, "Supporto fit incompleto"):
            runner.verify_history(ck, history, recipe, campaign, roles, pops, nparams, nactive)

    def test_metadata_subset(self):
        from src.protocol.manifest_builder import describe
        manifest=f.load_manifest();rows=[]
        # Piccola fixture, partizioni compatibili con le funzioni reali di metadata.
        for role,area,part in [('fit','a','fit'),('selection','b','selection'),('calibration','c','calibration')]:
            rs=[dict(part=part,area=area,climate='Csa',csv='csv',pos=f'{area}.npz:{i}') for i in range(16)]
            manifest['partitions'][role]=describe(rs);rows+=rs
        manifest['metadata_sha256']='fixture'
        with patch('src.protocol.manifest_builder.rows',return_value=(rows,'assign','fit','fixture')):
            actual,fit=runner.expected_metadata(manifest,8)
        self.assertEqual(len(fit),8);self.assertEqual(actual['selection']['n_windows'],2)
        self.assertEqual(actual['calibration']['areas'],['c']);self.assertEqual(actual['fit']['ids_sha256'],describe(fit)['ids_sha256'])
        with patch('src.protocol.manifest_builder.rows',return_value=(rows,'assign','fit','tampered')):
            with self.assertRaisesRegex(ValueError, "Metadata snapshot diversa"):
                runner.expected_metadata(manifest,8)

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

    @unittest.skipUnless(os.name == "posix", "Recovery del PID POSIX")
    def test_recover_interrupted_attempt_without_overwrite(self):
        r = d.stage_recipes(self.p, 'M0', {})[0]
        ev = SimpleNamespace(c=self.c)
        attempt = self.root / 'M0' / r['id'] / 'attempt_001'
        attempt.mkdir(parents=True)
        state = attempt / 'attempt.json'
        cmd = runner.attempt_command(self.root, r, attempt/'run', self.c)
        write_json(state, dict(recipe=r, command=cmd, identity=self.c['identity'], status='running'))
        before = sha256(state)
        lock = self.root / '.campaign.lock'
        with runner.exclusive(self.root):
            owner = lock.read_bytes()
            with self.assertRaisesRegex(ValueError, 'Processo attivo'):
                recovery.recover_lock(self.root, lock.name, reason='fixture', workers_stopped=True,
                                      interrupted=[state])
            with patch.object(recovery, 'process_is_alive', return_value=False):
                receipt = recovery.recover_lock(self.root, lock.name, reason='fixture', workers_stopped=True,
                                                interrupted=[state])
            self.assertEqual((receipt.parent/lock.name).read_bytes(), owner)
        self.assertFalse(lock.exists())
        def child(command, **_):
            path = Path(command[command.index('--run-dir')+1])
            path.mkdir()
            write_json(path/'proof.json', {'fixture': True})
        def verify(folder, recipe, evidence):
            return {'run_dir':str(folder)}, f.pin_external([folder/'proof.json'])
        with patch.object(f,'protocol_identity',return_value=self.c['identity']), \
             patch.object(runner.subprocess,'run',side_effect=child):
            result,pins=runner.run_attempt(self.root,r,ev,execute=True,retry_reason='fixture',verifier=verify)
        self.assertIn('attempt_002', result['run_dir'])
        self.assertEqual(pins[str(receipt)], sha256(receipt))
        self.assertEqual(sha256(state), before)

    def test_completed_m5_verifies_existing_output(self):
        out = self.root / 'm5'
        root = self.root / 'campaign'
        out.mkdir()
        root.mkdir()
        summary = root / runner.SUMMARY
        write_json(summary, {'finalists': ['cnn_grud']})
        result = out / 'm5_summary.json'
        write_json(result, {'fixture': True})
        write_json(root / gates.M5_ORDER, dict(campaign_sha256=sha256(summary), run_dir=str(out),
                                               status='completed', summary_sha256=sha256(result)))
        with patch.object(run_m5, 'verify_completed_campaign', return_value=read_json(summary)), \
             patch.object(run_m5, 'open_campaign', return_value=(self.c, self.p)), \
             patch.object(run_m5, 'Evidence') as reader:
            run_m5.execute(root, out, execute_m5=True)
            reader.assert_not_called()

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

    def synthetic_wis_ratification(self):
        record = gates.wis_template(self.root)
        return dict(record, decision="ratify_wis_support", approved_by=["Fixture 1", "Fixture 2", "Fixture 3"],
                    approved_on="fixture", wis_reason="regressione sintetica", wis_support_ratified=True)

    def test_wis_required_before_scientific_work(self):
        write_json(self.root / "campaign.json", self.c)
        with self.assertRaisesRegex(ValueError, "Ratifica WIS"):
            gates.check_wis_ratification(self.root)
        source = self.root / "synthetic-entry.json"
        write_json(source, gates.wis_template(self.root))
        with self.assertRaisesRegex(ValueError, "Ratifica WIS"):
            runner.register_wis_ratification(self.root, source)
        record = self.synthetic_wis_ratification()
        write_json(source, dict(record, campaign_sha256="wrong"))
        with self.assertRaisesRegex(ValueError, "campagna diversa"):
            runner.register_wis_ratification(self.root, source)
        write_json(source, record)
        runner.register_wis_ratification(self.root, source)
        path, digest = gates.check_wis_ratification(self.root)
        self.assertEqual(digest, sha256(source))
        self.assertEqual(path, self.root / gates.WIS_RATIFICATION)
        (self.root / "M1").mkdir()
        with self.assertRaisesRegex(ValueError, "M1 già iniziato"):
            runner.register_wis_ratification(self.root, source)

    def test_wis_ratification_is_automatic_before_m1(self):
        write_json(self.root / "campaign.json", self.c)
        path, digest = gates.ensure_wis_ratification(self.root)
        self.assertEqual(path, self.root / gates.WIS_RATIFICATION)
        record = read_json(path)
        self.assertEqual(record["decision"], "ratify_wis_support")
        self.assertIs(record["wis_support_ratified"], True)
        self.assertEqual(gates.ensure_wis_ratification(self.root), (path, digest))

    def test_m5_is_optional_and_cannot_follow_freeze_start(self):
        summary = self.root / runner.SUMMARY
        write_json(summary, {"fixture": True})
        self.assertEqual(gates.completed_m5_evidence(summary), {})
        m5 = self.root / "synthetic-m5"
        m5.mkdir()
        marker = self.root / gates.M5_ORDER
        state = dict(campaign_sha256=sha256(summary), run_dir=str(m5), status="running")
        write_json(marker, state)
        with self.assertRaisesRegex(ValueError, "incompleto"):
            gates.completed_m5_evidence(summary)
        report = m5 / "m5_summary.json"
        write_json(report, {"fixture": True})
        write_json(marker, dict(state, status="completed", summary_sha256=sha256(report)))
        self.assertEqual(gates.completed_m5_evidence(summary)[str(report)], sha256(report))
        gates.mark_selection_started(summary, self.root / "freeze", "synthetic")
        with patch.object(run_m5, "verify_completed_campaign") as verifier:
            with self.assertRaisesRegex(ValueError, "freeze di selezione"):
                run_m5.execute(self.root, m5, execute_m5=True)
            verifier.assert_not_called()

    def test_full_campaign_replay_and_tamper(self):
        self.exercise_campaign_replay(prefer_tsmixer=False)

    def test_simulated_tsmixer_promotion(self):
        summary = self.exercise_campaign_replay(prefer_tsmixer=True)
        self.assertEqual(summary["decision_m2"], ["A3", "G"])
        self.assertIn("M_H1", summary["decision_m3"])
        self.assertEqual(set(summary["finalists"]), {"gru_compact", "tsmixer"})
        self.assertEqual(set(summary["finalists"]["tsmixer"]), {"42", "43", "44"})
        self.assertEqual(summary["recommended_neural_family"], "tsmixer")

    def exercise_campaign_replay(self, *, prefer_tsmixer):
        """Child neurali e Ridge sintetici. Replay, ricette e summary reali."""
        n=6; y=np.full((n,3,3),.4);valid=np.ones_like(y,bool);last=np.full((n,3),.3)
        pops={s:dict(y=y,valid=valid,last=last,area=np.array(['a','a','b','b','c','c']),climate=np.array(['Csa']*n),
                     days=np.tile([5,10,20],(n,1))) for s in runner.INTERNAL}
        ev=SimpleNamespace(c=self.c,populations=lambda limit:({},pops,{},[]))
        write_json(self.root/'campaign.json',self.c);write_json(self.root/'scaler.json',{})
        write_json(self.root / gates.WIS_RATIFICATION, self.synthetic_wis_ratification())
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
            simulated_wis = {'C': .10, 'T': .12, 'G': .09, 'M': .08 if prefer_tsmixer else .11, 'D': .13}
            v = simulated_wis[r['ref']]
            v -= .005 if r['ablation'] != 'none' else 0
            v+=.001 if r['id'].endswith('H3') else 0
            result=self.record(r,v);result['run_dir']=str(folder)
            result.update(epochs=r['epochs'],steps=r['epochs']*158,validation_seconds=1.,best_epoch=1,n_parameters=100,mae_val=v)
            return result,f.pin_external(folder.iterdir())
        def ridge(folder,limit,e):return dict(run_dir=str(folder),limit=limit),f.pin_external(folder.iterdir())
        with patch.object(f,'protocol_identity',return_value=self.c['identity']),patch.object(runner,'open_campaign',return_value=(self.c,self.p)),patch.object(runner,'Evidence',return_value=ev),patch.object(runner,'verify_neural',side_effect=neural),patch.object(runner,'verify_ridge_run',side_effect=ridge),patch.object(runner.subprocess,'run',side_effect=child) as sp:
            for stage in d.STAGES:
                prev,states=runner.walk(self.root,self.c,self.p,ev,execute_stage=stage)
            self.assertEqual(sp.call_count,26)
            summary=runner.complete(self.root,self.c,self.p,ev,prev,states,write=True)
            self.assertEqual(summary['scientific_runs'],20);self.assertEqual(summary['scientific_epochs'],280);self.assertEqual(summary['scientific_steps'],280*158)
            self.assertEqual(runner.verify_completed_campaign(self.root/runner.SUMMARY),summary)
            self.assertEqual(sp.call_count,26)
            ratification = self.root / gates.WIS_RATIFICATION
            original = self.synthetic_wis_ratification()
            self.assertEqual(summary["inputs"][str(ratification)], sha256(ratification))
            write_json(ratification, dict(original, wis_reason="record modificato"))
            with self.assertRaisesRegex(ValueError, 'Registro stage non riproducibile'):
                runner.verify_completed_campaign(self.root/runner.SUMMARY)
            write_json(ratification, original)
            path=self.root/runner.SUMMARY;bad=dict(summary,scientific_runs=17);write_json(path,bad)
            with self.assertRaises(ValueError):runner.verify_completed_campaign(path)
            write_json(path,summary)
            table=self.root/'selection_comparison.csv';table.write_text('altered')
            with self.assertRaises(ValueError):runner.verify_completed_campaign(path)
        return summary


if __name__=='__main__':unittest.main()
