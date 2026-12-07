"""Compatibilità degli import e dell'identità dopo la migrazione R.3."""
from importlib import import_module
from pathlib import Path
import pickle
import unittest

from src.config import PROJECT_ROOT
from src.core.artifacts import sha256
from src.data import scaler
from src.evaluation import official, ridge_runner
from src.modeling import calibration, registry
from src.modeling.models import cnn_grud, tft
from src.protocol import experiment_manifest


class TestMigrationR3(unittest.TestCase):
    def test_historical_and_canonical_imports_share_modules(self):
        names = {
            "src.Prep.dataset": "src.data.dataset",
            "src.Prep.raw_data": "src.data.raw_data",
            "src.Eval.contracts": "src.data.contracts",
            "src.Eval.evaluator": "src.evaluation.evaluator",
            "src.Eval.official": "src.evaluation.official",
            "Modelli.training": "src.modeling.training",
            "Modelli.final_protocol": "src.protocol.final_protocol",
            "Modelli.main": "src.cli.train",
            "scripts.final_protocol": "src.cli.final_protocol",
            "scripts.orchestrator": "src.cli.orchestrator",
            "run_campaign": "src.cli.campaign",
        }
        for previous, canonical in names.items():
            self.assertIs(import_module(previous), import_module(canonical))
        for name in registry.AVAILABLE_MODELS:
            self.assertIs(import_module(f"Modelli.{name}"), registry.load_model_module(name))

    def test_legacy_serialized_symbol_paths(self):
        references = {
            b"cModelli.cnn_grud\nCNNGRUD\n.": cnn_grud.CNNGRUD,
            b"cModelli.tft\nTFT\n.": tft.TFT,
            b"cModelli.calibration\nCalibratedModel\n.": calibration.CalibratedModel,
            b"csrc.Prep.scaler\nArcsinhScaler\n.": scaler.ArcsinhScaler,
        }
        for serialized, expected in references.items():
            self.assertIs(pickle.loads(serialized), expected)

    def test_old_artifact_locations_and_canonical_runner_hash(self):
        self.assertEqual(cnn_grud.CKPT, PROJECT_ROOT / "Modelli/checkpoints/cnn_grud_best.pt")
        self.assertEqual(tft.CKPT, PROJECT_ROOT / "Modelli/checkpoints/tft_best.pt")
        self.assertEqual(experiment_manifest.MANIFEST_PATH, PROJECT_ROOT / "configs/split_manifest.json")
        self.assertEqual(official.OFFICIAL_METRICS_PATH, PROJECT_ROOT / "src/Eval/metrics.py")
        self.assertEqual(sha256(official.OFFICIAL_METRICS_PATH), official.OFFICIAL_SHA256)
        self.assertEqual(ridge_runner.runner_sha256(), sha256(Path(ridge_runner.__file__)))
