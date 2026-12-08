"""Regressioni P.5.2: dispatch e verifica degli artefatti (nessun dato reale)."""
from contextlib import redirect_stderr
import csv
import shutil
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch
from src.scripts import pipeline as pipeline_cli
from src.protocol import pipeline as p

DIGEST = '335468d026872812d60d5e30150b0d6f5215d0f892afb30cbc9630bca1fc66f5'
CODE = {'code_sha256': 'fixture-code', 'commit': None, 'dirty': False}
SCALER = {'source': 'fit_only', 'mean': [0.]}


def args_for(root):
    return pipeline_cli.parse_args(['--mode', 'pipeline', '--run-dir', str(root), '--batch', '8', '--val-batch', '8', '--device', 'cpu'])


def synthetic_metrics(pred, y):
    # Costruzione indipendente: pinball per quantile, mediana, interval score.
    error = y - pred[..., 1]
    pin = []
    for i, q in enumerate((.1, .5, .9)):
        d = y - pred[..., i]
        pin.append(np.where(d >= 0, q*d, -(1-q)*d).mean())
    return {'mae': float(np.abs(error).mean()), 'rmse': float(np.sqrt((error**2).mean())),
            'crps_quantile_approx': float(2*np.mean(pin)), 'picp': float(((y >= pred[..., 0]) & (y <= pred[..., 2])).mean()),
            'mpiw': float((pred[..., 2]-pred[..., 0]).mean())}


def fixture(folder, model, args):
    folder.mkdir()
    fit = {'split': 'train', 'n_windows': 128, 'ids_sha256': 'fit'}
    val, records = {}, {}
    for split in p.INTERNAL:
        ids = [f'{split}:0', f'{split}:1']
        val[split] = {'split': split, 'n_windows': 2, 'ids_sha256': hashlib.sha256(''.join(i+'\n' for i in ids).encode()).hexdigest()}
        records[split] = ids
    reserved = {s: {'areas': ['reserved-'+s]} for s in p.INTERNAL}
    provenance = {'train': fit, 'validation': val, 'calibration_reserved': reserved,
                  'experiment_manifest': {'sha256': DIGEST, 'subset_seed': 2026}}
    recipe = {k: getattr(args,k) for k in ('seed','limit','epochs','batch','val_batch','num_workers','device')}
    recipe.update(fixed_manifest=True, manifest_sha256=DIGEST, subset_seed=2026)
    ck = {'schema': 'greenearthnet.integration.v1','name': model,'debug': True,'args': recipe,
          'provenance': provenance,'scaler': SCALER,'code': CODE,'calibration': None,'epoch': 1}
    torch.save(ck, folder/'best.pt')
    (folder/'split_manifest.json').write_text('fixture')
    p.write_json(folder/'scaler.json', SCALER)
    p.write_json(folder/'calibration_reserved.json', reserved)
    p.write_json(folder/'persistence_prob.json', {'fit_provenance': fit})
    p.write_json(folder/'history.json', [{'selection_reduction':'equal','train':{'skipped_batches':0},
                 'validation':{s:{'loss':float(i+1),'skipped_batches':0} for i,s in enumerate(p.INTERNAL)},'selection_loss':float(sum(range(1,len(p.INTERNAL)+1)))/len(p.INTERNAL)}])
    for file in ('comparison.csv','comparison_macro.csv'):
        (folder/file).write_text('fixture')
    for split, ids in records.items():
        y = np.full((2,3,3), .25, dtype=np.float32)
        mask = np.ones_like(y, dtype=bool)
        for name in (model, *p.BASELINES):
            if name == 'persistence':
                values = (.125,.125,.125)
            elif name == 'persistence_prob':
                values = (.0,.125,.375)
            else:
                values = (.0,.25,.5) if model == 'cnn_grud' else (.125,.375,.5)
            pred = np.broadcast_to(np.array(values,dtype=np.float32), (2,3,3,3)).copy()
            prefix = folder/f'{name}_{split}'
            np.savez_compressed(str(prefix)+'_predictions.npz', sample_ids=np.array(ids), y_pred=pred,y_true=y,target_valid=mask)
            report = {'overall': synthetic_metrics(pred,y),'macro_overall': synthetic_metrics(pred,y),
                      'metadata': {'model_name':name,'split':split,'inference_only':False,'data':val[split],
                                   'scaler':SCALER,'code':CODE,'device':'cpu',
                                   'checkpoint':{'sha256':p.sha256(folder/'best.pt')} if name==model else None}}
            if name == 'persistence_prob': report['metadata']['baseline_fit'] = fit
            p.write_json(Path(str(prefix)+'_metrics.json'),report)
            Path(str(prefix)+'_metrics.csv').write_text('fixture')


def fake_modules():
    manifest = types.ModuleType('src.protocol.experiment_manifest'); manifest.MANIFEST_SHA256=DIGEST; manifest.SUBSET_SEED=2026
    evaluator = types.ModuleType('src.evaluation.evaluator')
    def compare(reports, section='overall', save_csv_path=None):
        with Path(save_csv_path).open('w', newline='') as f:
            w=csv.DictWriter(f, fieldnames=['model','split','mae','rmse','picp','mpiw']);w.writeheader()
            for r in reports:
                w.writerow({'model':r['metadata']['model_name'],'split':r['metadata']['split'], **{k:r[section][k] for k in ('mae','rmse','picp','mpiw')}})
    evaluator.build_comparison_table = compare
    return {'src.protocol.experiment_manifest':manifest,'src.evaluation.evaluator':evaluator}


def fake_sha(original):
    return lambda path: DIGEST if Path(path).name == 'split_manifest.json' else original(path)


class TestPipelineP52(unittest.TestCase):
    def test_public_dispatch(self):
        args = args_for('runs/example')
        cmds = p.training_commands(args, Path('runs/example'))
        self.assertEqual(list(cmds), list(p.MODELS))
        for model, cmd in cmds.items():
            self.assertEqual(cmd[:3], [sys.executable, '-m', 'src.scripts.train'])
            self.assertIn('--fixed-manifest', cmd);
            self.assertIn('--baselines', cmd)
            self.assertEqual(cmd[cmd.index('--limit') + 1], '128')
            self.assertEqual(cmd[cmd.index('--scaler-path') + 1], str(Path('runs/example/scaler.json')))
            self.assertEqual(cmd[cmd.index('--run-dir') + 1], str(Path('runs/example') / model))
            self.assertNotIn('--official-final', cmd)

    def test_invalid_args_and_official_gate(self):
        for argv in [ ['--mode','eval','--split','val_id','--ckpt','x','--run-dir','r'],
                      ['--mode','eval','--split','custom','--ckpt','x','--run-dir','r'],
                      ['--mode','eval','--split','train_val','--ckpt','x','--run-dir','r','--limit','1'],
                      ['--mode','pipeline','--run-dir','r','--limit','0'],
                      ['--mode','pipeline','--run-dir','r','--split','train'],
                      ['--mode','predict','--split','custom','--ckpt','x','--run-dir','r'],
                      ['--mode','check','--split','ood_s'] ]:
            with self.subTest(argv=argv),redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                pipeline_cli.parse_args(argv)

    def test_output_path(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);data=root/'DATA';data.mkdir()
            self.assertEqual(p.output_path(root/'run',data),(root/'run').resolve())
            for path in (data,data/'out',root):
                with self.assertRaises(ValueError):p.output_path(path,data)
            (root/'run').mkdir()
            with self.assertRaises(ValueError):p.output_path(root/'run',data)

    def test_reload_dispatch(self):
        a=pipeline_cli.parse_args(['--mode','eval','--split','train_val','--ckpt','a.pt','--run-dir','r'])
        cmd=p.inference_command(a,Path('r'))
        self.assertNotIn('--scaler-path',cmd);self.assertNotIn('--limit',cmd)
        self.assertEqual(cmd[cmd.index('--split')+1],'train_val')

    def test_dry_run_no_output(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'run'
            with patch('sys.stdout',new=io.StringIO()):pipeline_cli.main(['--mode','pipeline','--run-dir',str(path),'--dry-run'])
            self.assertFalse(path.exists())

    def test_check_prediction_rejects_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)/'cnn_grud';a=args_for(Path(d));fixture(folder,'cnn_grud',a)
            path=folder/'cnn_grud_train_val_predictions.npz';rep=p.read_json(folder/'cnn_grud_train_val_metrics.json')
            expected=rep['metadata']['data'];p.check_prediction(path,expected,rep)
            rep['overall']['mae'] += .01
            with self.assertRaises(ValueError):p.check_prediction(path,expected,rep)
            rep=p.read_json(folder/'cnn_grud_train_val_metrics.json')
            with np.load(path,allow_pickle=False) as z: arr={k:z[k] for k in z.files}
            arr['y_pred'][0,0,0,0]=1
            np.savez_compressed(path,**arr)
            with self.assertRaises(ValueError):p.check_prediction(path,expected,rep)

    def test_paired_runs_and_dedup(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);a=args_for(root)
            with (patch.dict(sys.modules, fake_modules()),
                  patch.object(p, 'code_identity', return_value=CODE),
                  patch.object(p, 'sha256', side_effect=fake_sha(p.sha256))):
                results={}
                for name in p.MODELS:
                    fixture(root/name,name,a);results[name]=p.verify_run(root/name,name,a,SCALER)
                self.assertEqual(p.combine_runs(results,root),4*len(p.INTERNAL))
                self.assertEqual(len((root/'comparison.csv').read_text().splitlines()),1+4*len(p.INTERNAL))
                results['tft']['records'][('train_val','persistence_prob')][3][0,0,0,0]+=.001
                with self.assertRaises(ValueError):p.combine_runs(results,root)

    def test_successful_session_synthetic_children(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'run';a=args_for(root)
            class Scaler:
                def to_json(self,path):p.write_json(path,SCALER)
                def to_dict(self):return SCALER
            def child(cmd, cwd):
                fixture(Path(cmd[cmd.index('--run-dir')+1]), cmd[cmd.index('--model')+1], a)
            with patch.dict(sys.modules,fake_modules()),patch.object(p,'code_identity',return_value=CODE), \
                    patch.object(p,'prepare_scaler',return_value=(Scaler(),{})), \
                    patch.object(p,'run_child',side_effect=child),patch.object(p,'sha256',side_effect=fake_sha(p.sha256)):
                p.execute_pipeline(a,root,Path(d))
            state=p.read_json(root/'session.json')
            self.assertEqual(state['status'],'completed');self.assertEqual(state['comparison_rows'],4*len(p.INTERNAL))
            self.assertTrue(all(v['status']=='verified' for v in state['runs'].values()))
            self.assertTrue((root/'comparison.csv').is_file())

    def test_session_verifier_and_reload(self):
        from src.scripts import verify_pipeline as vp
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'run';a=args_for(root)
            class Scaler:
                def to_json(self,path):p.write_json(path,SCALER)
                def to_dict(self):return SCALER
            def child(cmd, cwd):
                fixture(Path(cmd[cmd.index('--run-dir')+1]), cmd[cmd.index('--model')+1], a)
            with (patch.dict(sys.modules,fake_modules()),
                  patch.object(p,'code_identity',return_value=CODE),
                  patch.object(p,'prepare_scaler',return_value=(Scaler(),{})),
                  patch.object(p,'run_child',side_effect=child),
                  patch.object(p,'sha256',side_effect=fake_sha(p.sha256))):
                p.execute_pipeline(a,root,Path(d))
                reload=Path(d)/'reload';reload.mkdir()
                for suffix in ('_metrics.json','_predictions.npz'):
                    name='tft_train_val'+suffix
                    shutil.copyfile(root/'tft'/name,reload/name)
                with patch.object(sys,'argv',['verify_pipeline','--run-dir',str(root),'--reload-tft',str(reload)]):
                    vp.main()
                # Elimina una riga di confronto: il verificatore deve rifiutare l'artefatto.
                path=root/'comparison.csv';lines=path.read_text().splitlines();path.write_text('\n'.join(lines[:-1])+'\n')
                with patch.object(sys,'argv',['verify_pipeline','--run-dir',str(root)]),self.assertRaises(ValueError):
                    vp.main()

    def test_failed_child_is_not_success(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'run';a=args_for(root)
            class Scaler:
                def to_json(self,path):p.write_json(path,SCALER)
                def to_dict(self):return SCALER
            with patch.dict(sys.modules,fake_modules()),patch.object(p,'code_identity',return_value=CODE), \
                    patch.object(p,'prepare_scaler',return_value=(Scaler(),{})), \
                    patch.object(p,'run_child',side_effect=subprocess.CalledProcessError(1,['test'])):
                with self.assertRaises(subprocess.CalledProcessError):p.execute_pipeline(a,root,Path(d))
            state=p.read_json(root/'session.json')
            self.assertEqual(state['status'],'failed');self.assertEqual(state['runs']['cnn_grud']['status'],'failed')
            self.assertEqual(state['runs']['tft']['status'],'pending');self.assertFalse((root/'comparison.csv').exists())


if __name__=='__main__':unittest.main()
