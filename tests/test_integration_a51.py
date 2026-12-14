"""Regressioni A.5.1a; non richiede gli split ufficiali o un training completo."""
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.config import FEATURE_NAMES
from src.preprocessing.scaler import ArcsinhScaler
from src.preprocessing.preprocessing import preprocess_window
from src.preprocessing.dataset import collate_greenearthnet
from src.preprocessing.contracts import adapt_daily_batch, model_inputs, prediction_diagnostics, validate_output
from src.evaluation.baselines import DeterministicPersistenceBaseline, ProbabilisticPersistenceBaseline
from src.evaluation.evaluator import evaluate_model, save_evaluation_results, build_comparison_table
from src.evaluation.report_metrics import compute_all_metrics
from src.modeling.losses import MaskedPinballLoss
from src.evaluation.plots import _plot_grouped_bars
from src.modeling.models import cnn_grud, tcn_delay, tft, tsmixer
from src.modeling.training import run_epoch, load_checkpoint, save_checkpoint
from src.preprocessing.splitting import SplitPolicy


def synthetic(scaler, length=7, future_len=5, has_target=True, never_observed=False):
    rng = np.random.default_rng(length)
    h = np.tile(scaler.feature_mean, (length, 1)).astype(np.float32)
    h[:, :8] += rng.normal(0, .1, (length, 8)).astype(np.float32)
    h[:, 18:] = np.nan
    h[[0, 2, 4], 18:] = np.array([[.3, .4, .2], [.4, .45, .3], [.5, .5, .35]], dtype=np.float32)
    if never_observed:
        h[:, 20] = np.nan
    f = np.tile(scaler.feature_mean, (future_len, 1)).astype(np.float32)
    f[:, 18:] = np.nan
    f[:, :8] += rng.normal(0, .1, (future_len, 8)).astype(np.float32)
    target = np.tile([.55, .52, .4], (3, 1)).astype(np.float32) if has_target else None
    if target is not None:
        target[1, 0] = np.nan
    sample = preprocess_window(h, f, target, np.array([0, 2, future_len - 1], dtype=np.int64), "Cfb", scaler)
    sample["is_spatial_val"] = False
    return sample


class TestA51(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        cls.device = torch.device(os.environ.get("A51_TEST_DEVICE", "cpu"))
        if cls.device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("Test MPS richiesto ma non disponibile.")
        cls.scaler = ArcsinhScaler()
        cls.samples = [synthetic(cls.scaler), synthetic(cls.scaler, 9, 7, never_observed=True)]

    def batch(self, labeled=True):
        samples = self.samples if labeled else [synthetic(self.scaler, has_target=False)]
        b = collate_greenearthnet(samples)
        b["sample_ids"] = [f"synthetic:{i}" for i in range(len(samples))]
        return b

    def models(self):
        return (cnn_grud.build_model(FEATURE_NAMES, self.scaler, {"hidden": 16, "channels": 8, "dropout": 0.}),
                tft.build_model(FEATURE_NAMES, self.scaler, {"hidden": 16, "heads": 1, "dropout": 0.}),
                tsmixer.build_model(FEATURE_NAMES, self.scaler,
                                    {"hidden": 16, "n_blocks": 2, "ff_dim": 24, "dropout": 0.}),
                tcn_delay.build_model(FEATURE_NAMES, self.scaler,
                                      {"hidden": 16, "n_blocks": 2, "ff_dim": 24, "max_delay": 4, "dropout": 0.}))

    def test_cli_mode_parsing(self):
        from unittest.mock import patch
        from src.scripts.train import parse_args

        for model in ("cnn_grud", "tft", "tsmixer", "tcn_delay"):
            for mode in ("train", "eval", "predict"):
                with self.subTest(model=model, mode=mode):
                    argv = [
                        "main.py", "--mode", mode,
                        "--model", model,
                        "--run-dir", "runs/test_cli"
                    ]
                    if mode != "train":
                        argv += [
                            "--split", "train_val",
                            "--ckpt", "dummy.pt"
                        ]
                    with patch("sys.argv", argv):
                        args = parse_args()
                    self.assertEqual(args.model, model)
                    self.assertEqual(args.mode, mode)

    def test_adapter_allowlist(self):
        b = self.batch()
        b["unknown_future_label"] = torch.ones(2)
        clean = model_inputs(b, self.device)
        self.assertNotIn("target_norm", clean)
        self.assertNotIn("target_valid", clean)
        self.assertNotIn("has_target", clean)
        self.assertNotIn("is_spatial_val", clean)
        self.assertNotIn("sample_ids", clean)
        self.assertNotIn("unknown_future_label", clean)
        d = adapt_daily_batch(clean)
        self.assertEqual(d["history"].shape[-1], 21)
        self.assertEqual(d["future"].shape[-1], 18)
        self.assertEqual(d["history_observed"].dtype, torch.float32)
        self.assertTrue(torch.equal(d["history_padding"].cpu(), ~b["history_valid_mask"]))

    def test_models_forward_backward(self):
        b = self.batch()
        for model in self.models():
            with self.subTest(model=type(model).__name__):
                model.to(self.device).train()
                p = model(model_inputs(b, self.device))
                validate_output(p, 2)
                raw = self.scaler.inverse_transform_target(p, target_axis=-2)
                validate_output(raw, 2)
                loss = MaskedPinballLoss().to(self.device)(p, b["target_norm"].to(self.device), b["target_valid"].to(self.device))
                loss.backward()
                self.assertTrue(any(x.grad is not None and x.grad.abs().sum().item() > 0 for x in model.parameters()))
                self.assertTrue(all(x.grad is None or torch.isfinite(x.grad).all() for x in model.parameters()))

    def test_decay_not_dead(self):
        torch.manual_seed(42)
        enc = cnn_grud.GRUDEncoder(4, hidden=8).to(self.device)
        x = torch.tensor([[[.8, .7, .6], [.8, .7, .6], [.8, .7, .6], [.8, .7, .6]]], device=self.device)
        mask = torch.zeros_like(x); mask[:, 0] = 1
        emb = torch.zeros((1, 4, 4), device=self.device)
        pad = torch.zeros((1, 4), dtype=torch.bool, device=self.device)
        h, _ = enc(emb, x, mask, pad)
        h.square().sum().backward()
        grad = enc.gamma_x_w.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().sum().item(), 0)

    def test_padding_and_causality(self):
        b = self.batch()
        one = collate_greenearthnet([self.samples[0]])
        padded = dict(b)
        for prefix in ("history", "future"):
            padded[f"{prefix}_seq"] = b[f"{prefix}_seq"].masked_fill(~b[f"{prefix}_valid_mask"][..., None], 1000)
        modified = dict(b)
        modified["future_seq"] = b["future_seq"].clone()
        for i, pos in enumerate(b["future_target_positions"][:, 0]):
            modified["future_seq"][i, int(pos)+1:int(b["future_lengths"][i]), :18] += 3
        with torch.no_grad():
            for model in self.models():
                with self.subTest(model=type(model).__name__):
                    model.to(self.device).eval()
                    p = model(model_inputs(b, self.device)).cpu()
                    p1 = model(model_inputs(one, self.device)).cpu()
                    changed = model(model_inputs(modified, self.device)).cpu()
                    torch.testing.assert_close(p[:1], p1, atol=2e-5, rtol=2e-5)
                    torch.testing.assert_close(p[:, 0], changed[:, 0], atol=2e-5, rtol=2e-5)
                    if model.name in ("tsmixer", "tcn_delay"):
                        torch.testing.assert_close(p, model(model_inputs(padded, self.device)).cpu())

    def test_new_models_causal_gradient(self):
        batch = self.batch()
        for model, future_key in zip(self.models()[2:], ("future_step_features", "future_seq")):
            with self.subTest(model=model.name):
                inputs = model_inputs(batch)
                future = inputs[future_key].clone().requires_grad_()
                inputs[future_key] = future
                pred = model.eval()(inputs)
                for lead in (0, 1):
                    gradient, = torch.autograd.grad(pred[:, lead, :, 1].sum(), future, retain_graph=lead == 0)
                    for i, sample in enumerate(gradient):
                        end = lead + 1 if model.name == "tsmixer" else int(batch["future_target_positions"][i, lead]) + 1
                        self.assertGreater(torch.count_nonzero(sample[:end]).item(), 0)
                        self.assertEqual(torch.count_nonzero(sample[end:]).item(), 0)

    def test_new_models_synthetic_optimizer_step_and_checkpoint(self):
        """Un solo passo unitario su tensori sintetici e reload del checkpoint."""
        batch = self.batch()
        valid = batch["target_valid"].bool()
        target = batch["target_norm"].masked_fill(~valid, float("nan"))
        policy = SplitPolicy().to_dict()
        scaler = ArcsinhScaler.from_dict(dict(
            self.scaler.to_dict(), source="fit_only",
            provenance=dict(split_policy=policy, fit_windows=2, fit_id_sha256="0" * 64),
        ))
        provenance = {"train": {"split": "train", "split_policy": policy, "scaler_source": "fit_only"}}
        cases = ((tsmixer, "no_future_weather"), (tcn_delay, "fixed_delays"))
        for module, ablation in cases:
            with self.subTest(model=module.NAME), tempfile.TemporaryDirectory() as out:
                hp = dict(hidden=8, n_blocks=2, ff_dim=12, max_delay=4, dropout=0.,
                          ablation=ablation, run_scope="exploratory")
                model = module.build_model(FEATURE_NAMES, scaler, hp)
                active = [p for p in model.parameters() if p.requires_grad]
                before = [p.detach().clone() for p in active]
                optimizer = torch.optim.AdamW(active)
                inputs = model_inputs(batch)
                pred = model(inputs)
                validate_output(pred, len(target))
                pred.retain_grad()
                loss = MaskedPinballLoss()(pred, target, valid)
                self.assertTrue(torch.isfinite(loss).item())
                loss.backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in active))
                self.assertEqual(torch.count_nonzero(pred.grad[~valid]).item(), 0)
                if module is tsmixer:
                    for block in model.blocks:
                        self.assertEqual(torch.count_nonzero(block.time_w1.grad[block.mask_t1 == 0]).item(), 0)
                        self.assertEqual(torch.count_nonzero(block.time_w2.grad[block.mask_t2 == 0]).item(), 0)
                optimizer.step()
                self.assertTrue(all(torch.isfinite(p).all() for p in active))
                self.assertTrue(any(not torch.equal(p, old) for p, old in zip(active, before)))

                path = Path(out) / "best.pt"
                save_checkpoint(path, model, module.NAME, hp, scaler, provenance, 1, {}, debug=True)
                loaded, loaded_scaler, record = load_checkpoint(path, "cpu")
                self.assertEqual(loaded_scaler.to_dict(), scaler.to_dict())
                self.assertEqual(record["args"]["ablation"], ablation)
                self.assertEqual(loaded.ablation, ablation)
                if module is tcn_delay:
                    self.assertTrue(all(not p.requires_grad and p.grad is None for p in model.delay_parameters()))
                    self.assertTrue(all(not p.requires_grad for p in loaded.delay_parameters()))
                    self.assertEqual(model.learned_delays(), loaded.learned_delays())
                with torch.no_grad():
                    torch.testing.assert_close(model.eval()(inputs), loaded(inputs), rtol=0, atol=0)

    def test_replay_neural_forward_checks_exported_values(self):
        from src.core.run_campaign import verify_neural_forward
        from src.preprocessing.dataset import GreenEarthNetDataset

        class SyntheticSelection(GreenEarthNetDataset):
            def __init__(self, examples):
                self.examples = examples
                self.sample_ids = [f"synthetic:{i}" for i in range(len(examples))]

            def __len__(self):
                return len(self.examples)

            def __getitem__(self, index):
                return self.examples[index]

        batch = self.batch()
        dataset = SyntheticSelection(self.samples)
        model = self.models()[2].eval()
        with torch.no_grad():
            normalized = model(model_inputs(batch))
            raw = self.scaler.inverse_transform_target(normalized, target_axis=-2).numpy()
        verify_neural_forward(model, self.scaler, dataset, "cpu", 2, batch["sample_ids"], raw)
        with self.assertRaisesRegex(ValueError, "predizioni diverse"):
            verify_neural_forward(model, self.scaler, dataset, "cpu", 2, batch["sample_ids"], raw + .1)

    def test_tcn_rejects_malformed_timeline(self):
        model = self.models()[-1]
        batch = model_inputs(self.batch())
        with self.assertRaisesRegex(ValueError, "Shape daily"):
            model(dict(batch, history_seq=batch["history_seq"][0, 0]))
        with self.assertRaisesRegex(ValueError, "Lunghezze daily"):
            model(dict(batch, history_lengths=batch["history_lengths"] + batch["history_seq"].shape[1]))
        with self.assertRaisesRegex(ValueError, "Posizioni target"):
            model(dict(batch, future_target_positions=batch["future_lengths"][:, None].expand(-1, 3)))

    def test_loss_nonfinite_and_mask(self):
        criterion = MaskedPinballLoss()
        y = torch.tensor([[[1., float("nan")]]])
        mask = torch.tensor([[[1., 0.]]])
        p = torch.tensor([[[[0., .5, 2.], [0., .5, 2.]]]], requires_grad=True)
        loss = criterion(p, y, mask)
        self.assertAlmostEqual(loss.item(), .15, places=6)
        loss.backward()
        self.assertTrue((p.grad[0, 0, 1] == 0).all())
        bad = p.detach().clone(); bad[..., 0] = float("nan")
        with self.assertRaises(ValueError):
            criterion(bad, y, mask)
        with self.assertRaises(ValueError):
            criterion.from_batch(p, {"target_norm": y})

    def test_metrics_and_distinct_scores(self):
        yt = np.full((2, 3, 3), .5)
        yp = np.full((2, 3, 3, 3), .6)
        last = np.full((2, 3), .4)
        report = compute_all_metrics(yt, yp, target_valid=np.ones_like(yt), last_clear_raw=last)
        m = report["overall"]
        for key, value in (("mae", .1), ("rmse", .1), ("wmape", .2), ("relmae_persistence", 1.),
                           ("wis", .1), ("crps", .08), ("pinball_loss", .05)):
            self.assertAlmostEqual(m[key], value, places=8)
        self.assertEqual(m["mase"], m["relmae_persistence"])
        self.assertNotEqual(m["crps"], m["wis"])
        self.assertNotIn("crps_quantile_approx", m)
        with self.assertRaises(ValueError):
            compute_all_metrics(yt, yp)

    def test_prediction_only_and_ids(self):
        b = self.batch(labeled=False)
        # Il predict funziona anche senza le chiavi target, non solo con placeholder.
        for k in ("has_target", "target_raw", "target_norm", "target_valid"):
            b.pop(k)
        model = DeterministicPersistenceBaseline(fallback_values=self.scaler.target_mean)
        report = evaluate_model(model, [b], inference_only=True, device=self.device)
        self.assertNotIn("overall", report)
        self.assertNotIn("y_true", report["predictions"])
        self.assertEqual(report["prediction_diagnostics"]["n_predictions"], 9)
        self.assertIsNone(report["prediction_diagnostics"]["quantile_crossing_rate"])
        self.assertIsNone(report["prediction_diagnostics"]["mpiw"])
        self.assertEqual(report["quantiles"], [0.5])
        self.assertEqual(report["metadata"]["prediction_quantiles"], [0.1, 0.5, 0.9])
        with tempfile.TemporaryDirectory() as tmp:
            paths = save_evaluation_results(report, tmp, save_predictions=True)
            with np.load(paths["predictions"], allow_pickle=False) as data:
                self.assertEqual(data["sample_ids"].tolist(), ["synthetic:0"])
                self.assertEqual(data["y_pred"].shape, (1, 3, 3, 3))
                self.assertNotIn("y_true", data.files)
        with self.assertRaises(ValueError):
            evaluate_model(model, [b], device=self.device)

    def test_eval_label_mask_and_mode(self):
        model = DeterministicPersistenceBaseline(fallback_values=self.scaler.target_mean)
        model.train()
        b = self.batch()
        report = evaluate_model(model, [b], device=self.device, return_predictions=True)
        self.assertTrue(model.training)
        self.assertEqual(report["overall"]["n_valid"], int(b["target_valid"].sum()))
        self.assertEqual(report["prediction_diagnostics"]["n_predictions"], 18)
        self.assertEqual(report["predictions"]["sample_ids"].tolist(), b["sample_ids"])
        self.assertNotIn("wis", report["overall"])
        self.assertNotIn("crps", report["overall"])
        self.assertNotIn("quantile_crossing_rate", report["overall"])
        np.testing.assert_allclose(
            report["predictions"]["last_clear_target_raw"],
            [[.5, .5, .35], [.5, .5, np.nan]], equal_nan=True,
        )
        with self.assertRaises(ValueError):
            evaluate_model(model, [b, self.batch(labeled=False)], device=self.device)

    def test_crossing_rejected_without_targets(self):
        p = torch.zeros((1, 3, 3, 3)); p[..., 0] = 1
        with self.assertRaises(ValueError):
            validate_output(p, 1)
        d = prediction_diagnostics(p.numpy())
        self.assertEqual(d["quantile_crossing_rate"], 1.)
        self.assertIsNone(d["mpiw"])

    def test_baseline_fit_guard(self):
        with self.assertRaises((ValueError, TypeError)):
            ProbabilisticPersistenceBaseline().fit([self.batch()])

    def test_training_guard_and_validation(self):
        m = self.models()[0].to(self.device)
        b = self.batch()
        with self.assertRaises(TypeError):
            run_epoch(m, [b], self.device, torch.optim.AdamW(m.parameters()))
        report = run_epoch(m, [b], self.device)
        self.assertEqual(report["n_valid"], int(b["target_valid"].sum()))
        self.assertTrue(np.isfinite(report["loss"]))

    def test_legacy_checkpoint_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "legacy.pt"
            torch.save({"model": {}}, p)
            with self.assertRaises(ValueError):
                load_checkpoint(p, self.device)

    def test_comparison_group_and_na(self):
        import pandas as pd
        import matplotlib.pyplot as plt
        report = {"metadata": {"n_samples": 100, "model_name": "M", "split": "internal"},
                  "by_climate": {"Cfa": {"n_samples": 4, "n_valid": 36, "rmse": .2}}}
        table = build_comparison_table([report], section="by_climate", group="Cfa", metrics=("rmse",))
        self.assertEqual(int(table.iloc[0]["n_samples"]), 4)
        self.assertEqual(int(table.iloc[0]["n_valid"]), 36)
        fig, ax = plt.subplots()
        try:
            df = pd.DataFrame([{"model": "A", "split": "S", "rmse": .2},
                               {"model": "B", "split": "S", "rmse": np.nan}])
            _plot_grouped_bars(ax, df, "rmse", "rmse", "synthetic")
            self.assertTrue(any(t.get_text() == "N/A" for t in ax.texts))
            self.assertTrue(any(np.isnan(p.get_height()) for p in ax.patches))
            with self.assertRaises(ValueError):
                _plot_grouped_bars(ax, pd.concat([df, df]), "rmse", "rmse", "duplicates")
        finally:
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
