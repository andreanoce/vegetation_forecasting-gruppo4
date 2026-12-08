"""Regressioni P.4: indipendenza, riproducibilita' e robustezza dello schema."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src import config
from src.preprocessing.dataset import GreenEarthNetDataset, create_dataloader
from src.preprocessing.preprocessing import preprocess_window
from src.preprocessing.raw_data import RawArea
from src.preprocessing.scaler import ArcsinhScaler
from src.preprocessing.splitting import SplitPolicy
from fixtures_preprocessing import example, write_area, object_array, synthetic_policy


class TestRegressions(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "DATA"
        self.train = self.root / "train_multi_output_clear_sky"
        self.val = self.root / "val_chopped_multi_output_clear_sky"
        self.ood_s = self.root / "ood-s_chopped_multi_output_clear_sky"
        self.ood_t = self.root / "ood-t_chopped_multi_output_clear_sky"
        p = patch.multiple(config, DATA_DIR=self.root, TRAIN_DIR=self.train,
                           VAL_ID_DIR=self.val, OOD_S_DIR=self.ood_s, OOD_T_DIR=self.ood_t,
                           TRAIN_SCALER_PATH=self.train / "scaler.json")
        p.start(); self.addCleanup(p.stop)
        self.fit_payload = write_area(self.train, "FIT", ["2019-05-01"] * 8 + ["2019-07-08"])
        self.held = write_area(self.train, "HELD", ["2019-05-01"])
        # FIT: finestre 0-7 nel fit, finestra 8 in validation; HELD fuori elenco (esclusa).
        self.policy = synthetic_policy(self.train, {"FIT.npz"}, cutoff="2019-06-15", val_start="2019-06-22",
                                       pattern=["fit"] * 8 + ["selection"])
        self.kw = {"policy": self.policy}
        self.eval_payload = write_area(self.val, "VAL", ["2020-05-01"])
        self.scaler = ArcsinhScaler(stats_dict=config.OFFICIAL_TRAIN_SCALER_STATS)

    def test_scaler_independent_of_validation_and_eval(self):
        before = ArcsinhScaler.fit_on_train(self.policy).to_dict()
        for path, data, index in ((self.train / "FIT.npz", self.fit_payload, -1),
                                  (self.train / "HELD.npz", self.held, 0),
                                  (self.val / "VAL.npz", self.eval_payload, 0)):
            data["history"][index][:, 0] += 1000
            # Conserva i NaN originali per rispettare la maschera.
            data["target"][index] += 1000
            np.savez(path, **data)
        after = ArcsinhScaler.fit_on_train(self.policy).to_dict()
        self.assertEqual(before, after)

    def test_loader_seed_reproducibility(self):
        def order(seed):
            loader = create_dataloader("train", scaler=self.scaler, seed=seed, **self.kw)
            return list(loader.sampler)
        a, b, c = order(42), order(42), order(43)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertEqual(sorted(a), list(range(8)))

    def test_future_noise_ignored(self):
        p = self.train / "FIT.npz"
        area = RawArea(p, self.train, trusted_pickle=True)
        before = area.window(0)
        # Un campo non utilizzabile come covariata: il loader non deve leggerlo.
        self.fit_payload["future_noise"] = np.full((9, 3), 1e9)
        np.savez(p, **self.fit_payload)
        after = RawArea(p, self.train, trusted_pickle=True).window(0)
        np.testing.assert_array_equal(before.history, after.history)
        np.testing.assert_array_equal(before.future, after.future)

    def test_causal_future_changes_do_not_change_history(self):
        h, f, t, pos = example()
        a = preprocess_window(h, f, t, pos, "Csa", self.scaler)
        f[-1, :8] += 100
        b = preprocess_window(h, f, t, pos, "Csa", self.scaler)
        for key in ("history_seq", "hist_clear_steps", "history_observed_mask", "last_clear_target_raw"):
            np.testing.assert_array_equal(a[key], b[key])
        np.testing.assert_array_equal(a["future_seq"][:-1], b["future_seq"][:-1])
        self.assertFalse(np.array_equal(a["future_seq"][-1], b["future_seq"][-1]))

    def test_timeline_corruption_rejected(self):
        self.fit_payload["history_timestamps"][0][1] = "2019-05-09"
        np.savez(self.train / "FIT.npz", **self.fit_payload)
        with self.assertRaises(ValueError):
            RawArea(self.train / "FIT.npz", self.train, trusted_pickle=True).window(0)

    def test_custom_18_features_unlabeled(self):
        folder = Path(self.temp.name) / "hidden"
        payload = write_area(folder, "H", ["2024-01-01"], include_target=False, include_meta=False)
        payload["future"] = object_array([x[:, :18] for x in payload["future"]])
        payload.pop("future_mask")
        payload.pop("history_mask")
        payload.pop("target_timestamps")
        np.savez(folder / "H.npz", **payload)
        ds = GreenEarthNetDataset(data_dir=folder, scaler=self.scaler, trusted_custom_npz=True)
        x = ds[0]
        self.assertFalse(x["has_target"])
        self.assertFalse(x["target_valid"].any())
        self.assertEqual(x["future_observed_mask"].shape[1], 18)

    def test_eval_disables_augmentation(self):
        ds = GreenEarthNetDataset("val_id", scaler=self.scaler, allow_official_evaluation=True,
                                   climate_dropout_prob=1., weather_dropout_prob=1.)
        self.assertEqual(ds.weather_dropout_prob, 0.)
        self.assertEqual(ds.climate_dropout_prob, 0.)
        a, b = ds[0], ds[0]
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])


if __name__ == "__main__":
    unittest.main()
