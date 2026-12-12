"""Regressioni P.5.1: metadati sintetici, nessun accesso a target o split ufficiali."""
from __future__ import annotations

import copy
import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from torch.utils.data import Dataset, Subset

from src.protocol import experiment_manifest as em
from src.protocol import advanced_protocol as ap
from src.preprocessing.contracts import dataset_provenance
from src.scripts.build_experiment_manifest import describe, FOLDER


class MetaDataset(Dataset):
    """Double del Dataset per controlli solo su metadati; __getitem__ vietato."""
    def __init__(self, split, rows, manifest):
        self.split = split
        self.sample_ids = [f'{FOLDER}/{r["pos"]}' for r in rows]
        self.area = np.array([r['area'] for r in rows])
        self.climate = np.array([r['climate'] for r in rows])
        self.semantic_keys = [(r['area'], r['csv'], r['pos']) for r in rows]
        self.partitions = [r['part'] for r in rows]
        self.policy = SimpleNamespace(to_dict=lambda: manifest['split_policy'])
        self.scaler = SimpleNamespace(source='fit_only', provenance={
            'fit_id_sha256': manifest['scaler_fit_id_sha256'],
            'fit_windows': manifest['partitions']['fit']['n_windows']})

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, index):
        raise AssertionError('I controlli manifest non devono leggere i campioni.')


def rows(area, part, climate, n):
    return [dict(area=area, part=part, climate=climate, pos=f'{area}.npz:{i}', csv=f'{area}_{i//2}.csv')
            for i in range(n)]


class TestExperimentManifest(unittest.TestCase):
    def setUp(self):
        # Split casuale per finestra: selection e calibration condividono le aree della validation.
        val = rows('V1', 'selection', 'Csa', 12) + rows('V2', 'selection', 'Dfb', 10)
        for i, r in enumerate(val):
            r['part'] = 'calibration' if i % 3 == 0 else 'selection'
        self.parts = {
            'fit': rows('F1', 'fit', 'Csa', 10) + rows('F2', 'fit', 'Dfb', 10),
            'selection': [r for r in val if r['part'] == 'selection'],
            'calibration': [r for r in val if r['part'] == 'calibration'],
        }
        self.manifest = {'split_policy': {'synthetic': True}, 'scaler_fit_id_sha256': 'x'*64,
                         'partitions': {k: describe(v) for k,v in self.parts.items()}}
        self.train = MetaDataset('train', self.parts['fit'], self.manifest)
        self.val = {'train_val': MetaDataset('train_val', val, self.manifest)}
        p = patch('src.preprocessing.dataset.GreenEarthNetDataset', MetaDataset)
        p.start(); self.addCleanup(p.stop)

    def recipe(self, seed=42, limit=8):
        return dict(seed=seed, limit=limit, fixed_manifest=True, manifest_sha256=em.MANIFEST_SHA256,
                    subset_seed=em.SUBSET_SEED, calibration_fraction=0., val_reduction='equal')

    def selection(self, limit=2):
        selection, reserved = {}, {}
        for k,ds in self.val.items():
            sel,cal=em.split_fixed_validation(ds,self.manifest)
            selection[k]=ap.sample_subset(sel,limit,em.SUBSET_SEED)
            reserved[k]=ap.provenance_with_areas(ap.sample_subset(cal,limit,em.SUBSET_SEED))
        return selection,reserved

    def test_pinned_manifest_and_tamper(self):
        m=em.load_manifest()
        self.assertEqual(m['partitions']['fit']['n_windows'],40408)
        self.assertEqual(m['partitions']['selection']['n_windows'],5491)
        self.assertEqual(m['partitions']['calibration']['n_windows'],5520)
        self.assertEqual(m['split_policy']['train_cutoff_date'],'2019-05-06')
        self.assertEqual(len(m['split_policy']['train_areas']),31)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'manifest.json';path.write_bytes(em.MANIFEST_PATH.read_bytes()+b' ')
            with patch.object(em,'MANIFEST_PATH',path), self.assertRaises(ValueError):
                em.load_manifest()

    def test_partition_and_tampering(self):
        em.check_partition(self.train,self.manifest,'fit')
        for bad in (Subset(self.train,list(reversed(range(len(self.train))))), Subset(self.train,[0])):
            with self.assertRaises(ValueError): em.check_partition(bad,self.manifest,'fit')
        bad=copy.deepcopy(self.train);bad.climate[0]='Cfb'
        with self.assertRaises(ValueError): em.check_partition(bad,self.manifest,'fit')
        bad=copy.deepcopy(self.train);bad.semantic_keys[0]=('F1','other.csv','F1.npz:0')
        with self.assertRaises(ValueError): em.check_partition(bad,self.manifest,'fit')
        bad=copy.deepcopy(self.train);bad.scaler.provenance['fit_id_sha256']='bad'
        with self.assertRaises(ValueError): em.check_partition(bad,self.manifest,'fit')

    def test_partition_separation_and_complete_root(self):
        for split,ds in self.val.items():
            sel,cal=em.split_fixed_validation(ds,self.manifest)
            self.assertEqual(len(sel)+len(cal),len(ds))
            self.assertFalse({ds.sample_ids[i] for i in sel.indices} & {ds.sample_ids[i] for i in cal.indices})
            self.assertEqual({ds.partitions[i] for i in sel.indices}, {'selection'})
            self.assertEqual({ds.partitions[i] for i in cal.indices}, {'calibration'})
            with self.assertRaises(ValueError): em.split_fixed_validation(sel,self.manifest)
        bad=copy.deepcopy(self.manifest);bad['partitions']['calibration']['ids_sha256']='bad'
        with self.assertRaises(ValueError): em.split_fixed_validation(self.val['train_val'],bad)
        ds=copy.deepcopy(self.val['train_val']);ds.partitions[0]='selection'  # finestra spostata di ruolo
        with self.assertRaises(ValueError): em.split_fixed_validation(ds,self.manifest)

    def test_same_roles_across_model_seeds_and_reject_wrong_subset(self):
        sel,res=self.selection();fit=ap.sample_subset(self.train,8,em.SUBSET_SEED)
        loader=lambda ds: SimpleNamespace(dataset=ds)
        vals={k:loader(v) for k,v in sel.items()}
        with patch.object(em,'load_manifest',return_value=self.manifest):
            a=em.check_training_roles(SimpleNamespace(**self.recipe(42)),loader(fit),vals,res)
            b=em.check_training_roles(SimpleNamespace(**self.recipe(44)),loader(fit),vals,res)
            self.assertEqual(a,b)
            wrong=ap.sample_subset(self.train,8,42)
            with self.assertRaises(ValueError): em.check_training_roles(SimpleNamespace(**self.recipe()),loader(wrong),vals,res)
            bad=copy.deepcopy(res);bad['train_val']['ids_sha256']='bad'
            with self.assertRaises(ValueError): em.check_training_roles(SimpleNamespace(**self.recipe()),loader(fit),vals,bad)

    def test_reconstruct_validation_and_fit(self):
        sel,res=self.selection();expected={k:dataset_provenance(v) for k,v in sel.items()}
        fit=ap.sample_subset(self.train,8,em.SUBSET_SEED)
        ck={'args':self.recipe(44),'provenance':{'train':dataset_provenance(fit,fit=True)}}
        factory=lambda split,**kwargs: self.train if split=='train' else self.val[split]
        with patch.object(em,'load_manifest',return_value=self.manifest), \
             patch.object(ap,'verify_metadata_snapshot'), patch.object(ap,'GreenEarthNetDataset',side_effect=factory):
            for seed in (42,43,44):
                selection,cal=ap.reconstruct_validation(None,self.recipe(seed),expected,res)
                self.assertEqual({k:dataset_provenance(v) for k,v in selection.items()},expected)
                self.assertEqual({k:ap.provenance_with_areas(v) for k,v in cal.items()},res)
            self.assertEqual(dataset_provenance(ap.reconstruct_fit(None,ck),fit=True),ck['provenance']['train'])
            bad=copy.deepcopy(res);bad['train_val']['ids_sha256']='bad'
            with self.assertRaises(ValueError):ap.reconstruct_validation(None,self.recipe(),expected,bad)

    def test_recipe_and_stage_gates(self):
        for changes in ({'manifest_sha256':'bad'},{'subset_seed':42},{'calibration_fraction':.25},{'fixed_manifest':False}):
            with self.assertRaises(ValueError):em.recipe_manifest(dict(self.recipe(),**changes))
        with self.assertRaises(ValueError):em.recipe_manifest({'fixed_manifest':True})
        with self.assertRaises(ValueError):em.guard_stage(SimpleNamespace(mode='eval',split='ood_s',official_final=True))
        with self.assertRaises(ValueError):em.guard_stage(SimpleNamespace(mode='eval',split='custom'))
        with self.assertRaises(ValueError):em.guard_stage(SimpleNamespace(mode='train',limit=0,fixed_manifest=False))
        em.guard_stage(SimpleNamespace(mode='train',limit=8,fixed_manifest=True))
        from src import config
        with self.assertRaises(ValueError):
            em.guard_stage(SimpleNamespace(mode='predict',split='custom',data_dir=Path(config.DATA_DIR)/'ood_s'))
        with self.assertRaises(ValueError):
            em.check_training_roles(SimpleNamespace(limit=0),None,{},None)
        for ck in ({'debug':False,'args':{}},{'debug':True,'args':self.recipe()},{'debug':True,'args':{}}):
            with self.assertRaisesRegex(ValueError, 'dopo il freeze'):
                em.guard_calibration_stage(ck)
        with self.assertRaises(ValueError):em.guard_stage(SimpleNamespace(mode='eval',split='train_val',limit=1),{'debug':True,'args':self.recipe()})


if __name__=='__main__':
    unittest.main()
