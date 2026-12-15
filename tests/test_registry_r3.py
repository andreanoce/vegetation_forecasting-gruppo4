"""Contratti dei modelli, delle ricette e degli ingressi storici."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.core import run_campaign
from src.scripts import train as main, pipeline
from src.modeling import ablations, training
from src.protocol import experiment_manifest as manifest
from src.protocol import final_protocol as final_contract
from src.scripts import final_protocol as final_cli
from src.scripts import run_advanced_evaluation, verify_ridge
from src.core.artifacts import sha256, write_json
from src.evaluation import advanced_sessions, ridge_verification
from src.modeling import checkpoints, integrated, registry
from src.protocol import campaign, final_workflow


class TestRegistryR3(unittest.TestCase):
    def test_available_historical_and_campaign_models(self):
        names = ("cnn_grud", "tft", "gru_compact", "tsmixer", "tcn_delay")
        self.assertEqual(registry.AVAILABLE_MODELS, names)
        self.assertEqual(pipeline.MODELS, names[:2])
        self.assertEqual(pipeline.MODEL_CHOICES, names)
        self.assertEqual(final_contract.FAMILIES, names[:5])
        self.assertEqual(ablations.FAMILIES, names)
        self.assertIs(training.MODELS, registry.MODEL_MODULES)
        self.assertIs(training.load_model_module, registry.load_model_module)
        for name in names:
            self.assertEqual(registry.load_model_module(name).NAME, name)
        with self.assertRaisesRegex(ValueError, "Modello non riconosciuto"):
            registry.load_model_module("all")

    def test_pinned_plan_rejects_mismatched_family(self):
        plan = manifest.load_plan()
        self.assertEqual({ref: spec["name"] for ref, spec in plan["reference_models"].items()},
                         registry.CAMPAIGN_REFERENCES)
        changed = deepcopy(plan)
        changed["reference_models"]["M"]["name"] = "tcn_delay"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plan.json"
            write_json(path, changed)
            with (patch.object(manifest, "PLAN_PATH", path),
                  patch.object(manifest, "PLAN_SHA256", sha256(path))):
                with self.assertRaisesRegex(ValueError, "registry della campagna"):
                    manifest.load_plan()

    def test_legacy_imports_reference_services(self):
        self.assertIs(main.execute, integrated.execute)
        self.assertIs(main.checkpoint_info, checkpoints.checkpoint_info)
        self.assertIs(pipeline.load_fixed_checkpoint, checkpoints.load_fixed_checkpoint)
        self.assertIs(run_campaign.verify_completed_campaign, campaign.verify_completed_campaign)
        self.assertIs(final_cli.freeze, final_workflow.freeze)
        self.assertIs(final_cli.calibrate, final_workflow.calibrate)
        self.assertIs(run_advanced_evaluation.verify_record, advanced_sessions.verify_record)
        self.assertIs(verify_ridge.verify, ridge_verification.verify)
