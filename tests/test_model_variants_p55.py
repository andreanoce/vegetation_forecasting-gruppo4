"""Regressioni P.5.5: architetture, rimozione dei blocchi, invarianti e ricetta."""
import unittest
import os
import sys
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from contextlib import ExitStack
from unittest.mock import patch

import torch
from src.config import FEATURE_NAMES
from src.preprocessing.scaler import ArcsinhScaler
from src.preprocessing.contracts import model_inputs, validate_output
from src.modeling.ablations import mask_features, validate_ablation
from src.modeling.training import load_model_module
from src.modeling.models.gru_compact import GRUCompact
from src.modeling.models.tcn_delay import DelayConv1d


def fixture():
    g=torch.Generator().manual_seed(721)
    n,th,tf=2,7,9
    rand=lambda *shape: torch.randn(*shape,generator=g)
    hpos=torch.tensor([[0,2,4],[0,2,6]])
    fpos=torch.tensor([[0,2,5],[1,4,8]])
    hv=torch.arange(th)[None,:]<torch.tensor([5,7])[:,None]
    fv=torch.arange(tf)[None,:]<torch.tensor([6,9])[:,None]
    h=rand(n,th,31)*hv[...,None];f=rand(n,tf,28)*fv[...,None]
    hm=torch.zeros(n,th,21,dtype=torch.bool);fm=torch.ones(n,tf,18,dtype=torch.bool)&fv[...,None]
    hm[...,:18]=hv[...,None]
    for i in range(n): hm[i,hpos[i],18:21]=True
    return {'history_seq':h,'future_seq':f,'history_observed_mask':hm,'future_observed_mask':fm,
            'history_valid_mask':hv,'future_valid_mask':fv,'history_lengths':hv.sum(1),'future_lengths':fv.sum(1),
            'hist_clear_steps':rand(n,3,30),'future_step_features':rand(n,3,35),
            'history_clear_positions':hpos,'future_target_positions':fpos,
            'last_clear_target_norm':rand(n,3),'last_clear_target_raw':rand(n,3),'climate_idx':torch.zeros(n,dtype=torch.long)}


def model(family,ablation='none',**kw):
    return load_model_module(family).build_model(FEATURE_NAMES,ArcsinhScaler(),
                      dict(hidden=16,channels=8,heads=1,dropout=0.,ablation=ablation,**kw))


class TestVariantsP55(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.device=torch.device(os.environ.get('A51_TEST_DEVICE','cpu'))

    def batch(self): return model_inputs(fixture(),self.device)

    def test_reference_parameter_counts(self):
        expected={'cnn_grud':182898,'tft':366996,'gru_compact':39660}
        for name,n in expected.items():
            with self.subTest(name=name):
                m=load_model_module(name).build_model(FEATURE_NAMES,ArcsinhScaler(),{})
                self.assertEqual(sum(p.numel() for p in m.parameters()),n)

    def test_compact_forward_backward(self):
        b=self.batch();m=model('gru_compact').to(self.device)
        pred=m(b);validate_output(pred,2)
        pred.square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))

    def test_compact_prefix(self):
        b=self.batch();m=model('gru_compact').to(self.device).eval();x=dict(b)
        x['future_step_features']=b['future_step_features'].clone();x['future_step_features'][:,1:]+=5
        with torch.no_grad():
            torch.testing.assert_close(m(b)[:,0],m(x)[:,0],rtol=2e-5,atol=2e-5)

    def test_calendar_all_views_and_no_mutation(self):
        b=self.batch();copies={k:v.clone() for k,v in b.items()};out=mask_features(b,'no_calendar')
        for k in ('history_seq','future_seq','hist_clear_steps','future_step_features','history_observed_mask','future_observed_mask'):
            self.assertTrue((out[k][...,11:18]==0).all());self.assertTrue(torch.equal(out[k][...,:11],b[k][...,:11]));self.assertTrue(torch.equal(out[k][...,18:],b[k][...,18:]))
        self.assertTrue(all(torch.equal(v,copies[k]) for k,v in b.items()))

    def test_future_weather_all_views_and_no_mutation(self):
        b=self.batch();copies={k:v.clone() for k,v in b.items()};out=mask_features(b,'no_future_weather')
        for key,extra in (('future_seq',(20,28)),('future_step_features',(18,34)),('future_observed_mask',(18,18))):
            x=out[key];self.assertTrue((x[...,:8]==0).all());self.assertTrue((x[...,extra[0]:extra[1]]==0).all())
            self.assertTrue(torch.equal(x[...,8:extra[0]],b[key][...,8:extra[0]]));self.assertTrue(torch.equal(x[...,extra[1]:],b[key][...,extra[1]:]))
        self.assertTrue(all(torch.equal(v,copies[k]) for k,v in b.items()))
        for k in ('history_seq','history_observed_mask','hist_clear_steps','future_target_positions','last_clear_target_norm'):
            self.assertTrue(torch.equal(out[k],b[k]))

    def test_feature_ablation_invariance_all_families(self):
        for ab,keys in [('no_calendar',{'history_seq':[(11,18)],'future_seq':[(11,18)],'hist_clear_steps':[(11,18)],'future_step_features':[(11,18)],'history_observed_mask':[(11,18)],'future_observed_mask':[(11,18)]}),
                        ('no_future_weather',{'future_seq':[(0,8),(20,28)],'future_step_features':[(0,8),(18,34)],'future_observed_mask':[(0,8)]})]:
            b=self.batch();x=dict(b)
            for k,spans in keys.items():
                v=x[k]=b[k].clone()
                for i,j in spans:
                    if v.dtype==torch.bool:v[...,i:j]=~v[...,i:j]
                    else:v[...,i:j]+=17
            for family in ('cnn_grud','tft','gru_compact','tsmixer','tcn_delay'):
                with self.subTest(family=family,ablation=ab):
                    m=model(family,ab).to(self.device).eval()
                    with torch.no_grad():torch.testing.assert_close(m(b),m(x),rtol=0,atol=0)

    def test_no_decay_preserves_cell_and_ignores_decay(self):
        torch.manual_seed(42);ref=model('cnn_grud');torch.manual_seed(42);m=model('cnn_grud','no_decay').to(self.device).eval()
        self.assertTrue(m.encoder.disable_decay)
        self.assertEqual(sum(p.numel() for p in m.parameters()),sum(p.numel() for p in ref.parameters()))
        self.assertEqual([k for k,p in m.named_parameters() if not p.requires_grad],['encoder.gamma_x_w','encoder.gamma_x_b','encoder.gamma_h.weight','encoder.gamma_h.bias'])
        b=self.batch()
        with torch.no_grad():
            old=m(b);m.encoder.gamma_x_w.fill_(100);m.encoder.gamma_x_b.fill_(-100);m.encoder.gamma_h.weight.fill_(100);m.encoder.gamma_h.bias.fill_(100)
            torch.testing.assert_close(old,m(b),rtol=0,atol=0)
        m.train();m(b).sum().backward()
        self.assertTrue(all(p.grad is None for p in m.parameters() if not p.requires_grad))
        self.assertTrue(m.encoder.cell.weight_ih.grad is not None)

    def test_no_attention_removes_only_attention(self):
        torch.manual_seed(42);ref=model('tft');torch.manual_seed(42);m=model('tft','no_attention')
        self.assertIsNone(m.attention);self.assertIsNone(m.attn_gate)
        common=ref.state_dict();expected={k for k in common if not k.startswith(('attention.','attn_gate.'))}
        self.assertEqual(set(m.state_dict()),expected)
        for k,v in m.state_dict().items(): self.assertTrue(torch.equal(v,common[k]))
        m.to(self.device).eval();b=self.batch()
        with torch.no_grad():validate_output(m(b),2)
        self.assertNotIn('attention',m.interp);self.assertIn('past_weights',m.interp)
        m.train();m(b).sum().backward();self.assertIsNotNone(m.encoder.weight_ih_l0.grad)

    def test_delay_kernel_matches_the_gaussian_definition(self):
        conv = DelayConv1d(2, 1, 3, 5, 1.0)
        with torch.no_grad():
            conv.delay_frac.copy_(torch.tensor([[0., .23, .95], [.14, .57, 1.]]))
            conv.weight.copy_(torch.tensor([[.2, -.3, .7], [.8, -.2, .4]]))
        delays = conv.delays().detach().double()[..., None]
        days = torch.arange(6, dtype=torch.float64)
        gaussian = torch.exp(-((days - delays) ** 2) / 2)
        reference = (conv.weight.detach().double()[..., None] * gaussian / gaussian.sum(-1, keepdim=True)).sum(1)
        torch.testing.assert_close(conv.kernel(), reference.float(), atol=1e-7, rtol=1e-6)

    def test_narrow_delay_kernel_between_days_has_finite_gradient(self):
        conv = DelayConv1d(1, 1, 1, 2, .01)
        with torch.no_grad():
            conv.delay_frac.fill_(.25)  # Centro a metà tra due giorni, entrambi exp(-1250).
            conv.weight.fill_(1.)
        kernel = conv.kernel()
        torch.testing.assert_close(kernel, torch.tensor([[.5, .5, 0.]]), rtol=0, atol=0)
        kernel[0, 1].backward()
        torch.testing.assert_close(conv.delay_frac.grad, torch.tensor([[5000.]]))
        self.assertTrue(torch.isfinite(conv.weight.grad).all())

    def test_delay_kernel_rejects_nonrepresentable_sigma(self):
        for sigma in (float("nan"), float("inf")):
            with self.subTest(sigma=sigma), self.assertRaises(ValueError):
                DelayConv1d(1, 1, 1, 2, sigma)
        with self.assertRaisesRegex(ValueError, "troppo piccola"):
            DelayConv1d(1, 1, 1, 2, 1e-22).kernel()

    def test_variants_roundtrip(self):
        for family,ab in (('cnn_grud','no_decay'),('tft','no_attention'),('gru_compact','none'),('gru_compact','no_calendar'),('gru_compact','no_future_weather')):
            a=model(family,ab).to(self.device).eval();b=model(family,ab).to(self.device).eval();b.load_state_dict(a.state_dict(),strict=True)
            x=self.batch()
            with torch.no_grad():torch.testing.assert_close(a(x),b(x),rtol=0,atol=0)

    def test_invalid_recipe(self):
        for family,ab in [('tft','no_decay'),('gru_compact','no_attention'),('cnn_grud','no_attention'),('gru_compact','bad')]:
            with self.assertRaises(ValueError):validate_ablation(family,ab)
        from src.scripts.train import parse_args
        with patch.object(sys,'argv',['main','--mode','train','--model','gru_compact','--ablation','no_decay','--run-dir','x','--limit','8']):
            with self.assertRaises(SystemExit):parse_args()

    def test_fixed_budget_trainer_runs_all_epochs_with_constant_lr(self):
        # Isola la logica di scheduling usando loss deliberatamente peggiorative.
        from src.modeling import training
        from src.preprocessing.splitting import SplitPolicy
        scaler=ArcsinhScaler(); policy=SplitPolicy().to_dict()
        class Loader:
            def __init__(self, split):
                self.dataset=SimpleNamespace(split=split,scaler=scaler,partitions=['selection'])
            def __len__(self):return 2
        tr=Loader('train'); va={s:Loader(s) for s in ('train_val',)}
        def info(ds,*a,**kw):return {'split':ds.split,'split_policy':policy,'scaler_source':'fit_only','n_windows':4}
        scores=iter([.1,.2,.3]); saved=[]; epoch=[]
        def run(m,loader,device,optimizer=None):
            if optimizer is not None:
                epoch.append(next(scores)); self.assertEqual(optimizer.param_groups[0]['lr'],.001)
            return dict(loss=epoch[-1],n_valid=36,skipped_batches=0,optimizer_steps=2 if optimizer is not None else 0,seconds=.1)
        def save(path,m,name,hp,scaler,prov,ep,row,**kw):saved.append(ep)
        args=SimpleNamespace(hidden=8,dropout=0.,ablation='none',lr=.001,wd=.0001,lr_factor=.5,lr_patience=0,
                             epochs=3,patience=1,limit=8,val_reduction='equal',fixed_budget=True)
        with TemporaryDirectory() as td, ExitStack() as stack:
            for name,fn in [('require_fit_loader',lambda l:info(l.dataset)),('dataset_provenance',info),
                            ('dataset_indices',lambda d:(d,[0])),('run_epoch',run),('save_checkpoint',save),
                            ('load_checkpoint',lambda *a: 'loaded')]:
                stack.enter_context(patch.object(training,name,side_effect=fn))
            stack.enter_context(patch('src.protocol.experiment_manifest.check_training_roles',return_value={'sha256':'fixture'}))
            stack.enter_context(patch('torch.optim.lr_scheduler.ReduceLROnPlateau',side_effect=AssertionError('Scheduler attivato')))
            reserved = {'train_val': info(va['train_val'].dataset)}
            result=training.fit_model(load_model_module('gru_compact'),args,tr,va,scaler,
                                      torch.device('cpu'),Path(td),calibration_reserved=reserved)
            h=json.loads((Path(td)/'history.json').read_text())
        self.assertEqual(result,'loaded');self.assertEqual(saved,[1]);self.assertEqual(len(h),3)
        self.assertTrue(all(r['fixed_budget'] and r['lr']==r['lr_used']==.001 and r['train']['optimizer_steps']==2 for r in h))

    def test_fixed_budget_parser_and_public_compact(self):
        from src.scripts.train import parse_args
        from src.scripts.pipeline import parse_args as public
        with patch.object(sys,'argv',['main','--mode','train','--model','gru_compact','--fixed-budget','--run-dir','x','--limit','8']):
            args=parse_args();self.assertTrue(args.fixed_budget);self.assertEqual(args.model,'gru_compact')
        self.assertEqual(public(['--mode','pipeline','--model','gru_compact','--run-dir','x']).model,'gru_compact')


if __name__=='__main__':unittest.main()
