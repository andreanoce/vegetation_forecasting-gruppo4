"""Regressioni A.5.1b: fixture NPZ della Foundation, nessun dato ufficiale."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src import config
from src.Prep.dataset import GreenEarthNetDataset
from src.Prep.scaler import ArcsinhScaler
from src.Eval.contracts import make_loader, dataset_provenance, model_inputs
from Modelli.advanced_protocol import (area_set, reserve_calibration, provenance_with_areas,
    reconstruct_validation, reconstruct_fit, sample_subset, climate_subset, eligible_climates,
    matched_training_sets, require_general_checkpoint)
from Modelli.calibration import (fit_interval_scale, scale_intervals, CalibratedModel, SCHEME, NOMINAL)
from Modelli.training import fit_model, load_checkpoint
from Modelli.finetune import freeze_encoder, train_variant
from Modelli import cnn_grud
from test_preprocessing_foundation import write_area


class TestCalibrationMath(unittest.TestCase):
    def setUp(self):
        self.device = torch.device(os.environ.get("A51_TEST_DEVICE", "cpu"))
        if self.device.type == "mps" and not torch.backends.mps.is_available():
            self.fail("MPS non disponibile.")

    def test_order_statistic_mask(self):
        p = np.broadcast_to(np.array([-1., 0., 1.]), (5, 3, 3, 3)).copy()
        y = np.broadcast_to(np.arange(15).reshape(5, 3, 1), (5, 3, 3)).astype(float).copy()
        mask = np.ones_like(y)
        mask[0, 0, 1] = 0
        y[0, 0, 1] = np.nan
        k, n = fit_interval_scale(dict(y_pred=p, y_true=y, target_valid=mask))
        self.assertEqual(n, [15, 14, 15])
        self.assertEqual(k, [11., 12., 11.])
        p2 = scale_intervals(torch.tensor(p, dtype=torch.float32, device=self.device), k).cpu().numpy()
        valid = mask.astype(bool)
        coverage = ((y >= p2[..., 0]) & (y <= p2[..., 2]) & valid).sum((0, 1)) / valid.sum((0, 1))
        self.assertTrue((coverage >= .8).all())

    def test_median_identity_and_bounds(self):
        p = torch.tensor([.1, .3, .7], device=self.device).expand(2, 3, 3, 3).clone()
        self.assertTrue(torch.equal(scale_intervals(p, [1., 1., 1.]), p))
        z = scale_intervals(p, [0., .5, 2.])
        self.assertTrue(torch.equal(z[..., 1], p[..., 1]))
        self.assertTrue(torch.equal(z[..., 0, 0], p[..., 0, 1]))
        self.assertTrue((z[..., 1:] >= z[..., :-1]).all())
        for k in ([1., -1., 1.], [1., float("nan"), 1.], [1., 1.]):
            with self.assertRaises(ValueError):
                scale_intervals(p, k)

    def test_degenerate_or_missing_rejected(self):
        y = np.ones((1, 3, 3)); mask = np.ones_like(y)
        p = np.ones((*y.shape, 3))
        with self.assertRaises(ValueError):
            fit_interval_scale(dict(y_pred=p, y_true=y, target_valid=mask))
        p[..., 0] = 0.; p[..., 2] = 2.; mask[..., 2] = 0
        with self.assertRaises(ValueError):
            fit_interval_scale(dict(y_pred=p, y_true=y, target_valid=mask))

    def test_cli_no_abbreviation(self):
        from Modelli.main import parse_args
        for name in ("cnn_grud", "tft"):
            with patch("sys.argv", ["main.py", "--mode", "train", "--model", name,
                                    "--run-dir", "runs/test", "--calibration-fraction", ".25"]):
                args = parse_args()
                self.assertEqual(args.model, name)
                self.assertEqual(args.calibration_fraction, .25)


class TestAdvancedIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.device = torch.device(os.environ.get("A51_TEST_DEVICE", "cpu"))
        if self.device.type == "mps" and not torch.backends.mps.is_available():
            self.fail("MPS non disponibile.")
        temp = tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        train = self.root / "DATA" / "train_multi_output_clear_sky"
        patcher = patch.multiple(config, DATA_DIR=train.parent, TRAIN_DIR=train,
                                 TRAIN_SCALER_PATH=train / "scaler.json")
        patcher.start(); self.addCleanup(patcher.stop)
        for area in sorted(config.SPATIAL_VAL_AREAS):
            write_area(train, Path(area).stem, ["2019-05-01", "2019-07-08"])
        for i in range(3):
            area = f"A51B_FIT{i}"
            payload = write_area(train, area, ["2019-05-01", "2019-05-20", "2019-07-08"])
            if i == 2:
                payload["climate"] = np.array(["Cfb"] * 3)
                np.savez(train / f"{area}.npz", **payload)
                p = train / f"{area}.json"
                meta = json.loads(p.read_text())
                for r in meta["metadata_records"]:
                    r["climate"] = "Cfb"
                p.write_text(json.dumps(meta))
        self.scaler = ArcsinhScaler.fit_on_train()
        self.train = GreenEarthNetDataset("train", scaler=self.scaler)
        self.val = {s: GreenEarthNetDataset(s, scaler=self.scaler) for s in ("train_val_s", "train_val_t")}

    def reservations(self, limit=1):
        selected, reserved = {}, {}
        for s, ds in self.val.items():
            selected[s], cal = reserve_calibration(ds, .25, 42, limit)
            reserved[s] = provenance_with_areas(cal)
            self.assertFalse(area_set(selected[s]) & area_set(cal))
        return selected, reserved

    def test_reservation_reconstruction_and_guard(self):
        selected, reserved = self.reservations()
        recipe = dict(seed=42, limit=4, calibration_fraction=.25)
        expected = {s: dataset_provenance(ds) for s, ds in selected.items()}
        again, cal = reconstruct_validation(self.scaler, recipe, expected, reserved)
        self.assertEqual({s: dataset_provenance(ds) for s, ds in again.items()}, expected)
        self.assertEqual({s: provenance_with_areas(ds) for s, ds in cal.items()}, reserved)
        bad = copy.deepcopy(reserved); bad["train_val_s"]["ids_sha256"] = "bad"
        with self.assertRaises(ValueError):
            reconstruct_validation(self.scaler, recipe, expected, bad)
        with self.assertRaises(ValueError):
            reserve_calibration(self.train, .25, 42)

    def test_matched_climate_sets(self):
        selected, _ = self.reservations(limit=0)
        self.assertIn("Csa", eligible_climates(self.train, selected))
        c, g = matched_training_sets(self.train, "Csa", 2, 42)
        self.assertEqual(len(c), len(g))
        self.assertEqual(len(climate_subset(c, "Csa")), len(c))
        dataset_provenance(g, fit=True)
        with self.assertRaises(ValueError):
            matched_training_sets(self.train, "unknown", 2, 42)
        with self.assertRaises(ValueError):
            matched_training_sets(self.val["train_val_s"], "Csa", 2, 42)

    def test_calibrated_checkpoint_and_finetune(self):
        torch.manual_seed(42)
        args = SimpleNamespace(seed=42, limit=4, calibration_fraction=.25, hidden=8, channels=4,
            kernel=3, dropout=0., lr=.001, wd=.0001, lr_factor=.5, lr_patience=2,
            epochs=1, patience=2, val_reduction="pooled", batch=2, val_batch=2)
        fit = sample_subset(self.train, args.limit, args.seed)
        selected, reserved = self.reservations()
        base_dir = self.root / "base"; base_dir.mkdir()
        base, scaler, parent = fit_model(cnn_grud, args, make_loader(fit, 2, shuffle=True),
            {s: make_loader(ds, 2) for s, ds in selected.items()}, self.scaler, self.device,
            base_dir, calibration_reserved=reserved)
        self.assertEqual(dataset_provenance(reconstruct_fit(scaler, parent), fit=True), parent["provenance"]["train"])
        self.assertEqual(parent["provenance"]["calibration_reserved"], reserved)
        record = dict(scheme=SCHEME, scale="raw", nominal=NOMINAL, target_names=list(config.TARGET_NAMES),
                      quantiles=list(config.QUANTILES), factors=[.5, 2., 1.], n_valid=[9, 9, 9], fit=reserved)
        ck = dict(parent, calibration=record)
        path = self.root / "cal.pt"; torch.save(ck, path)
        wrapped, _, restored = load_checkpoint(path, self.device)
        self.assertIsInstance(wrapped, CalibratedModel)
        batch = next(iter(make_loader(selected["train_val_s"], 2)))
        with torch.no_grad():
            raw = scaler.inverse_transform_target(base(model_inputs(batch, self.device)), target_axis=-2)
            p = wrapped(model_inputs(batch, self.device))
            self.assertTrue(torch.equal(raw[..., 1], p[..., 1]))
            torch.testing.assert_close(p, scale_intervals(raw, record["factors"]))
        with self.assertRaises(ValueError):
            require_general_checkpoint(restored)
        bad = copy.deepcopy(ck); bad["calibration"]["factors"][0] = -1.
        torch.save(bad, path)
        with self.assertRaises(ValueError):
            load_checkpoint(path, self.device)
        # Il controllo di congelamento e budget usa il trainer condiviso sul fit.
        model = copy.deepcopy(base); freeze_encoder(model)
        frozen = {k: v.detach().clone() for k, v in model.named_parameters() if not v.requires_grad}
        ft_args = SimpleNamespace(seed=42, limit=2, climate="Csa", batch=2, val_batch=2,
                                  lr=.0001, wd=.0001, epochs=1, freeze_encoder=True)
        sub = sample_subset(fit, 2, 42)
        restored, ft_ck, _, steps = train_variant(model, "fine_tuned", sub, selected, scaler,
                            parent, "0" * 64, ft_args, self.device, self.root)
        self.assertEqual(steps, 1)
        self.assertTrue(ft_ck["debug"])
        self.assertEqual(ft_ck["provenance"]["finetuning"]["optimizer_steps"], 1)
        for k, v in restored.named_parameters():
            if k in frozen:
                self.assertTrue(torch.equal(v, frozen[k]))
        with self.assertRaises(ValueError):
            require_general_checkpoint(ft_ck)


if __name__ == "__main__":
    unittest.main()
