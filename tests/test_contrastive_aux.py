"""Ricetta A5 `contrastive_aux` (TCN-Delay): InfoNCE come termine ausiliario della pinball."""
import unittest
from unittest.mock import patch

import torch

from src.modeling import training
from src.modeling.ablations import validate_ablation
from src.modeling.losses import info_nce
from src.modeling.models.tcn_delay import CONTRASTIVE_LAMBDA
from src.preprocessing.contracts import model_inputs, validate_output
from test_model_variants_p55 import fixture, model


def supervised(n_invalid=True):
    """Batch con target; alcuni target non validi contengono NaN, come i placeholder reali."""
    b = fixture()
    g = torch.Generator().manual_seed(5)
    y = torch.randn(2, 3, 3, generator=g)
    valid = torch.ones(2, 3, 3)
    if n_invalid:
        valid[1, 2] = 0          # step interamente mancante: esce dalle coppie
        valid[0, 1, 2] = 0       # un solo indice mancante: lo step resta
        y[valid == 0] = float("nan")
    return dict(b, target_norm=y, target_valid=valid, has_target=torch.ones(2, dtype=torch.bool),
                areas=["A", "A"], periods=torch.tensor([[0, 40], [100, 140]]))


def tcn(ablation, seed=0):
    torch.manual_seed(seed)
    return model("tcn_delay", ablation, n_blocks=1, ff_dim=16, max_delay=4)


class TestContrastiveAux(unittest.TestCase):
    def test_recipe_only_for_tcn_delay(self):
        self.assertEqual(validate_ablation("tcn_delay", "contrastive_aux"), "contrastive_aux")
        for family in ("cnn_grud", "tft", "gru_compact", "tsmixer"):
            with self.subTest(family=family), self.assertRaises(ValueError):
                validate_ablation(family, "contrastive_aux")

    def test_reference_init_unchanged_and_extra_heads_only(self):
        ref, var = tcn("none").state_dict(), tcn("contrastive_aux").state_dict()
        extra = set(var) - set(ref)
        self.assertTrue(extra and all(k.split(".")[0] in ("proj_weather", "proj_vi", "logit_scale") for k in extra))
        for k, v in ref.items():
            torch.testing.assert_close(var[k], v, rtol=0, atol=0)

    def test_inference_ignores_contrastive_heads_and_needs_no_target(self):
        ref, var = tcn("none").eval(), tcn("contrastive_aux").eval()
        x = model_inputs(fixture())
        self.assertNotIn("target_norm", x)
        with torch.no_grad():
            pred = var(x)
            torch.testing.assert_close(pred, ref(x), rtol=0, atol=0)
        validate_output(pred, 2)
        self.assertIsNone(var._aux_z)

    def test_aux_loss_finite_with_missing_targets_and_gradients(self):
        m = tcn("contrastive_aux").train()
        b = supervised()
        m(model_inputs(b))
        aux = m.aux_loss(model_inputs(b) | {k: b[k] for k in ("areas", "periods")}, b["target_norm"], b["target_valid"])
        self.assertTrue(torch.isfinite(aux))
        aux.backward()
        for name in ("logit_scale", "proj_vi.0.weight", "proj_weather.0.weight", "stem.weight"):
            p = dict(m.named_parameters())[name]
            with self.subTest(name=name):
                self.assertTrue(p.grad is not None and torch.isfinite(p.grad).all())

    def test_negatives_exclude_only_same_area_overlapping_periods(self):
        m = tcn("contrastive_aux").train()
        b = supervised(n_invalid=False)
        seen = {}
        def spy(a, v, scale, excluded):
            seen["x"] = excluded
            return info_nce(a, v, scale, excluded)
        with patch("src.modeling.losses.info_nce", side_effect=spy):
            for periods, cross in (([[0, 40], [100, 140]], False), ([[0, 40], [30, 70]], True)):
                b["periods"] = torch.tensor(periods)
                m(model_inputs(b))
                m.aux_loss(model_inputs(b) | {k: b[k] for k in ("areas", "periods")}, b["target_norm"], b["target_valid"])
                x = seen["x"]
                with self.subTest(periods=periods):
                    self.assertTrue(x[:3, :3].all() and x[3:, 3:].all())   # stessa finestra
                    self.assertEqual(bool(x[:3, 3:].any()), cross)        # stessa area: solo se sovrapposte

    def test_aux_loss_requires_training_forward(self):
        m = tcn("contrastive_aux").eval()
        b = supervised()
        with torch.no_grad():
            m(model_inputs(b))
        with self.assertRaises(RuntimeError):
            m.aux_loss(model_inputs(b), b["target_norm"], b["target_valid"])

    def test_info_nce_masks_false_negatives(self):
        torch.manual_seed(1)
        a, scale = torch.randn(4, 8), torch.tensor(2.0)
        self.assertLess(float(info_nce(a, a, scale)), float(info_nce(a, torch.randn(4, 8), scale)))
        # Righe 0 e 1 nello stesso gruppo: il loro negativo reciproco non conta.
        b = a.clone(); b[1] = a[0]
        same = torch.tensor([0, 0, 1, 2])
        same = same[:, None] == same[None, :]
        self.assertLess(float(info_nce(a, b, scale, same)), float(info_nce(a, b, scale)))
        self.assertEqual(float(info_nce(a[:1], a[:1], scale)), 0.0)

    def test_run_epoch_reports_pinball_and_aux_separately(self):
        m = tcn("contrastive_aux")
        loader = [supervised()]
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        with patch.object(training, "require_fit_loader", return_value={}):
            tr = training.run_epoch(m, loader, torch.device("cpu"), opt)
        va = training.run_epoch(m, loader, torch.device("cpu"))
        self.assertEqual(tr["aux_weight"], CONTRASTIVE_LAMBDA)
        self.assertTrue(tr["aux_loss"] > 0 and tr["optimizer_steps"] == 1)
        self.assertNotIn("aux_loss", va)   # la validation resta la sola pinball

    def test_reference_run_epoch_unchanged(self):
        m = tcn("none")
        with patch.object(training, "require_fit_loader", return_value={}):
            tr = training.run_epoch(m, [supervised()], torch.device("cpu"), torch.optim.AdamW(m.parameters()))
        self.assertNotIn("aux_loss", tr)

    def test_checkpoint_roundtrip(self):
        a, b = tcn("contrastive_aux", seed=1), tcn("contrastive_aux", seed=2)
        b.load_state_dict(a.state_dict(), strict=True)
        x = model_inputs(fixture())
        with torch.no_grad():
            torch.testing.assert_close(a.eval()(x), b.eval()(x), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
