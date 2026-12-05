"""Smoke test del blocco P.2-P.3 (solo unittest, nessun dataset esterno richiesto)."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings

import numpy as np
import torch

from src import config
from src.Prep.dataset import GreenEarthNetDataset, collate_greenearthnet, create_dataloader
from src.Prep.preprocessing import preprocess_window, apply_weather_sensor_dropout
from src.Prep.raw_data import RawArea, find_npz_files
from src.Prep.scaler import ArcsinhScaler
from src.Prep.splitting import SplitPolicy, classify_train_window
from scripts.orchestrator import verify_batch


def example(n_history=5, n_future=4, value=2.0):
    """Tre osservazioni storiche, tre giorni target e un buco meteo."""
    h = np.full((n_history, 21), value, dtype=np.float32)
    f = np.full((n_future, 21), value + 1, dtype=np.float32)
    h[:, 18:] = np.nan
    h[[0, 2, n_history - 1], 18:] = np.array([.2, .4, .1], dtype=np.float32)
    f[:, 18:] = np.nan
    h[1, 0] = np.nan
    h[1, 3] = np.nan
    f[0, 0] = np.nan
    t = np.tile(np.array([.3, .5, .2], dtype=np.float32), (3, 1))
    pos = np.array([0, 1, n_future - 1], dtype=np.int64)
    return h, f, t, pos


def object_array(items):
    out = np.empty(len(items), dtype=object)
    for i, x in enumerate(items):
        out[i] = x
    return out


def write_area(root: Path, area: str, dates, *, include_target=True, include_meta=True):
    root.mkdir(parents=True, exist_ok=True)
    hs, fs, ts, pos, hds, fds, tds, records = [], [], [], [], [], [], [], []
    for i, start in enumerate(dates):
        h, f, t, po = example(value=float(i + 2))
        hd = np.datetime64(start) + np.arange(len(h)).astype('timedelta64[D]')
        fd = hd[-1] + np.arange(1, len(f) + 1).astype('timedelta64[D]')
        td = fd[po]
        hs.append(h); fs.append(f); ts.append(t); pos.append(po)
        hds.append(hd.astype(str)); fds.append(fd.astype(str)); tds.append(td.astype(str))
        records.append(dict(area=area, csv=f'{area}_{i}.csv', climate='Csa',
                            history_start=str(hd[0]), history_end=str(hd[-1]),
                            future_start=str(td[0]), future_end=str(td[-1])))
    payload = dict(history=object_array(hs), future=object_array(fs),
                   history_mask=object_array([~np.isfinite(x) for x in hs]),
                   future_mask=object_array([~np.isfinite(x) for x in fs]),
                   history_timestamps=object_array(hds), future_timestamps=object_array(fds),
                   target_timestamps=np.stack(tds), climate=np.array(['Csa'] * len(hs)),
                   future_target_positions=np.stack(pos))
    if include_target:
        payload.update(target=np.stack(ts), target_mask=~np.isfinite(np.stack(ts)))
    np.savez(root / f'{area}.npz', **payload)
    if include_meta:
        (root / f'{area}.json').write_text(json.dumps(dict(area=area, feature_names=config.FEATURE_NAMES,
            target_names=config.TARGET_NAMES, metadata_records=records)), encoding='utf-8')
    return payload


class TestCore(unittest.TestCase):
    def setUp(self):
        self.scaler = ArcsinhScaler(stats_dict=config.OFFICIAL_TRAIN_SCALER_STATS)

    def transform(self, n_history=5, n_future=4):
        h, f, t, pos = example(n_history, n_future)
        item = preprocess_window(h, f, t, pos, 'Csa', self.scaler)
        item['is_spatial_val'] = False
        return item

    def test_split_boundaries(self):
        cases = [('31TXX.npz', '2019-06-01', '2019-06-30', 'fit'),
                 ('31TXX.npz', '2019-06-01', '2019-07-01', 'excluded'),
                 ('31TXX.npz', '2019-07-07', '2019-08-01', 'excluded'),
                 ('31TXX.npz', '2019-07-08', '2019-08-01', 'val_t'),
                 ('29TPH.npz', '2019-06-01', '2019-06-30', 'val_s')]
        for area, start, end, expected in cases:
            self.assertEqual(classify_train_window(area, start, end), expected)
        self.assertEqual(classify_train_window('31TXX.npz', '2019-06-01', '2019-06-30',
                                               future_end='2019-07-01'), 'excluded')
        with self.assertRaises(ValueError):
            SplitPolicy('2019-07-09', '2019-07-08')

    def test_scaler_roundtrip_numpy_and_torch(self):
        x = np.arange(21, dtype=np.float32)[None, :]
        np.testing.assert_allclose(self.scaler.inverse_transform_features(self.scaler.transform_features(x)), x,
                                   rtol=2e-5, atol=5e-4)
        t = torch.tensor([[[[.1, .2, .3], [.2, .4, .6], [.3, .5, .9]]]], dtype=torch.float64)
        z = self.scaler.transform_target(t, target_axis=-2)
        torch.testing.assert_close(self.scaler.inverse_transform_target(z, target_axis=-2), t)
        with self.assertRaises(ValueError):
            self.scaler.inverse_transform_target(z)
        np.testing.assert_allclose(self.scaler.inverse_transform_target(z.numpy(), target_axis=-2), t.numpy(), atol=1e-6)
        self.assertEqual(ArcsinhScaler.from_dict(self.scaler.to_dict()).to_dict(), self.scaler.to_dict())

    def test_scaler_invalid_stats_and_overflow(self):
        for field, value in [('var', -1.0), ('mean', np.nan), ('target_var', np.inf)]:
            bad = copy.deepcopy(config.OFFICIAL_TRAIN_SCALER_STATS)
            bad[field][0] = value
            with self.assertRaises(ValueError):
                ArcsinhScaler(stats_dict=bad)
        with self.assertRaises(OverflowError):
            self.scaler.inverse_transform_target(np.full(3, 1000.0))
        with self.assertRaises(OverflowError):
            self.scaler.inverse_transform_target(torch.full((3,), 1000.0))
        # Un valore grande ma rappresentabile non viene tagliato a 15.
        z = np.full(3, 20.0, np.float32)
        np.testing.assert_allclose(self.scaler.transform_target(self.scaler.inverse_transform_target(z)), z, atol=1e-6)

    def test_masks_and_causal_imputation(self):
        h, f, t, po = example()
        f[0, 1] = 9999
        fm = ~np.isfinite(f); fm[0, 1] = True
        h[1, 3] = 10000; hm = ~np.isfinite(h); hm[1, 3] = True
        tm = ~np.isfinite(t); tm[0, 1] = True
        s = preprocess_window(h, f, t, po, 'Csa', self.scaler, tm, history_mask=hm, future_mask=fm)
        self.assertEqual(s['history_seq'][1, 0], s['history_seq'][0, 0])
        self.assertEqual(s['future_seq'][0, 0], s['history_seq'][-1, 0])
        self.assertEqual(s['history_seq'][1, 3], 0)
        self.assertFalse(s['future_observed_mask'][0, 1])
        self.assertEqual(s['future_seq'][0, 1], s['history_seq'][-1, 1])
        self.assertEqual(s['target_norm'][0, 1], 0)
        self.assertEqual(s['target_raw'][0, 1], 0)
        self.assertEqual(s['target_valid'][0, 1], 0)

    def test_future_vi_rejected_or_masked(self):
        h, f, t, po = example()
        f[:, 18:] = 999.0
        with self.assertRaises(ValueError):
            preprocess_window(h, f, t, po, 'Csa', self.scaler)
        mask = ~np.isfinite(f); mask[:, 18:] = True
        x = preprocess_window(h, f, t, po, 'Csa', self.scaler, future_mask=mask)
        f[:, 18:] = -999.0
        y = preprocess_window(h, f, t, po, 'Csa', self.scaler, future_mask=mask)
        np.testing.assert_array_equal(x['future_seq'], y['future_seq'])
        np.testing.assert_array_equal(x['future_step_features'], y['future_step_features'])

    def test_target_independence(self):
        h, f, t, po = example()
        x = preprocess_window(h, f, t, po, 'Csa', self.scaler)
        y = preprocess_window(h, f, t + 0.3, po, 'Csa', self.scaler)
        for k in x:
            if k not in ('target_raw', 'target_norm'):
                np.testing.assert_array_equal(x[k], y[k], err_msg=k)

    def test_no_silent_reconstruction_or_clipping(self):
        h, f, t, po = example()
        for positions in (np.array([0, 0, 3]), np.array([-1, 1, 3]), np.array([0, 1, 9]),
                          np.array([0, 1, 2]), np.array([1, 0, 3], dtype=np.uint64)):
            with self.assertRaises(ValueError):
                preprocess_window(h, f, t, positions, 'Csa', self.scaler)
        h[0, 18:] = np.nan
        with self.assertRaises(ValueError):
            preprocess_window(h, f, t, po, 'Csa', self.scaler)

    def test_padding_and_contract(self):
        batch = collate_greenearthnet([self.transform(5, 4), self.transform(7, 6)])
        verify_batch(batch)
        self.assertEqual(tuple(batch['history_seq'].shape), (2, 7, 31))
        self.assertEqual(tuple(batch['future_seq'].shape), (2, 6, 28))
        self.assertFalse(batch['history_observed_mask'][0, 5:].any())
        self.assertFalse(batch['future_valid_mask'][0, 4:].any())

    def test_dropout_cache_independence(self):
        item = self.transform()
        saved = copy.deepcopy(item)
        mask = np.array([True, False, False, True, False, False, False, False])
        out = apply_weather_sensor_dropout(item, mask)
        verify_batch(collate_greenearthnet([out]))
        for k in item:
            np.testing.assert_array_equal(item[k], saved[k])
        self.assertFalse(out['history_observed_mask'][:, [0, 3]].any())
        self.assertTrue((out['future_step_features'][:, [18, 21]] == 0).all())


class TestDataIntegration(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'DATA'
        self.train = self.root / 'train_multi_output_clear_sky'
        self.val = self.root / 'val_chopped_multi_output_clear_sky'
        self.ood_s = self.root / 'ood-s_chopped_multi_output_clear_sky'
        self.ood_t = self.root / 'ood-t_chopped_multi_output_clear_sky'
        patcher = patch.multiple(config, DATA_DIR=self.root, TRAIN_DIR=self.train, VAL_ID_DIR=self.val,
                                 OOD_S_DIR=self.ood_s, OOD_T_DIR=self.ood_t,
                                 TRAIN_SCALER_PATH=self.train/'scaler.json')
        patcher.start(); self.addCleanup(patcher.stop)
        self.policy = SplitPolicy(spatial_val_areas=frozenset({'HELD.npz'}))
        self.kw = dict(spatial_val_areas={'HELD.npz'})
        self.raw = write_area(self.train, 'FIT', ['2019-05-01', '2019-05-20', '2019-06-27', '2019-07-08'])
        write_area(self.train, 'HELD', ['2019-05-01'])
        self.val_payload = write_area(self.val, 'VAL', ['2020-05-01'])
        write_area(self.ood_s, 'OOD', ['2020-05-01'])
        write_area(self.ood_t, 'OOD', ['2020-05-01'])

    def test_paths_and_symlink(self):
        for split in config.TRAIN_FAMILY_SPLITS:
            self.assertEqual(config.resolve_dataset_folder(split, self.root), self.train.resolve())
            for path in [self.val, self.ood_s, self.ood_t, Path(self.temp.name)]:
                with self.assertRaises(ValueError):
                    config.resolve_dataset_folder(split, path)
        alias = Path(self.temp.name)/'alias'
        alias.symlink_to(self.train, target_is_directory=True)
        self.assertEqual(config.resolve_dataset_folder('train', alias), self.train.resolve())
        (self.train/'injected.npz').symlink_to(self.val/'VAL.npz')
        with self.assertRaises(ValueError):
            find_npz_files(self.train, trusted_root=self.train)

    def test_fit_only_and_partitions(self):
        scaler = ArcsinhScaler.fit_on_train(self.policy)
        self.assertEqual(scaler.provenance['fit_windows'], 2)
        h, f = self.raw['history'], self.raw['future']
        expected = np.concatenate([h[0], h[1], f[0], f[1]], axis=0)
        np.testing.assert_allclose(scaler.feature_mean, np.nanmean(expected.astype(np.float64), axis=0))
        np.testing.assert_allclose(scaler.feature_var, np.nanvar(expected.astype(np.float64), axis=0))
        datasets = {s: GreenEarthNetDataset(s, scaler=scaler, **self.kw)
                    for s in ('train', 'train_val_t', 'train_val_s', 'train_val')}
        self.assertEqual([len(datasets[s]) for s in datasets], [2, 1, 1, 2])
        fit, vt, vs, combined = (set(datasets[s].sample_ids) for s in datasets)
        self.assertFalse(fit & vt or fit & vs or vt & vs)
        self.assertEqual(combined, vt | vs)
        self.assertTrue(all(datasets['train_val_s'].is_spatial_val))
        self.assertFalse(any(datasets['train_val_t'].is_spatial_val))
        with self.assertRaises(ValueError):
            GreenEarthNetDataset('train', scaler=scaler, spatial_val_areas=set())
        for seed in (42, 43):
            loader = create_dataloader('train', scaler=scaler, batch_size=2, seed=seed, **self.kw)
            verify_batch(next(iter(loader)))
        p = Path(self.temp.name)/'fit.json'
        scaler.to_json(p)
        self.assertEqual(ArcsinhScaler.from_json(p).to_dict(), scaler.to_dict())
        with self.assertRaises(ValueError):
            scaler.to_json(self.train/'scaler.json')
        with self.assertRaises(FileExistsError):
            scaler.to_json(p)

    def test_fit_provenance_mismatch(self):
        scaler = ArcsinhScaler.fit_on_train(self.policy)
        bad = scaler.to_dict(); bad['provenance']['fit_id_sha256'] = '0'*64
        with self.assertRaises(ValueError):
            GreenEarthNetDataset('train', scaler=ArcsinhScaler.from_dict(bad), **self.kw)

    def test_hidden_unlabeled(self):
        hidden = Path(self.temp.name)/'hidden'
        write_area(hidden, 'H', ['2024-05-01'], include_target=False, include_meta=False)
        ds = GreenEarthNetDataset(data_dir=hidden, scaler=ArcsinhScaler(stats_dict=config.OFFICIAL_TRAIN_SCALER_STATS))
        self.assertFalse(ds.is_training)
        batch = collate_greenearthnet([ds[0]])
        verify_batch(batch)
        self.assertFalse(batch['has_target'].any())
        self.assertEqual(batch['target_valid'].sum().item(), 0)
        with self.assertRaises(ValueError):
            GreenEarthNetDataset('train', data_dir=hidden, scaler=ArcsinhScaler(stats_dict=config.OFFICIAL_TRAIN_SCALER_STATS), **self.kw)
        with self.assertRaises(ValueError):
            GreenEarthNetDataset(data_dir=hidden)

    def test_official_eval_retains_semantic_collisions(self):
        # Stesse date e CSV, dati numerici distinti: due ID posizionali.
        write_area(self.val, 'VAL', ['2020-05-01', '2020-05-01'])
        p = self.val/'VAL.json'; meta = json.loads(p.read_text())
        meta['metadata_records'][1]['csv'] = meta['metadata_records'][0]['csv']
        p.write_text(json.dumps(meta))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            ds = GreenEarthNetDataset('val_id', scaler=ArcsinhScaler(stats_dict=config.OFFICIAL_TRAIN_SCALER_STATS))
        self.assertEqual(len(ds), 2)
        self.assertEqual(ds.semantic_collisions, 1)
        self.assertEqual(len(set(ds.sample_ids)), 2)
        self.assertTrue(caught)

    def test_metadata_mismatch_detected(self):
        p = self.train/'FIT.json'; meta = json.loads(p.read_text())
        meta['feature_names'] = list(reversed(meta['feature_names']))
        p.write_text(json.dumps(meta))
        with self.assertRaises(ValueError):
            RawArea(self.train/'FIT.npz', self.train)


if __name__ == '__main__':
    unittest.main()
