"""Regressioni delle utility condivise su file e backend simulati."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from src.scripts import train as main, pipeline
from src.protocol import session_recovery
from src.protocol.advanced_protocol import file_sha256
from src.scripts import orchestrator
from src.core import artifacts, paths, runtime
from src.preprocessing.batch_validation import verify_batch
from src.modeling import integrated


class TestCoreR3(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()

    def test_artifacts_keep_bytes_and_legacy_entrypoints(self):
        self.assertIs(pipeline.read_json, artifacts.read_json)
        self.assertIs(pipeline.write_json, artifacts.write_json)
        self.assertIs(pipeline.sha256, artifacts.sha256)
        self.assertIs(file_sha256, artifacts.sha256)
        file = self.root / "artifact.json"
        value = {"z": "à", "a": [1, False]}
        expected = b'{\n  "z": "\\u00e0",\n  "a": [\n    1,\n    false\n  ]\n}\n'
        artifacts.write_json(file, value)
        self.assertEqual(file.read_bytes(), expected)
        self.assertEqual(artifacts.read_json(file), value)
        self.assertEqual(session_recovery.file_digest(file), hashlib.sha256(expected).hexdigest())
        self.assertIsNone(session_recovery.file_digest(self.root / "missing"))
        with self.assertRaises(ValueError):
            artifacts.write_json(file, {"invalid": float("nan")})
        self.assertEqual(file.read_bytes(), expected)
        self.assertEqual(list(self.root.iterdir()), [file])

    def test_output_path_policies_and_symlinks(self):
        data = self.root / "data"
        data.mkdir()
        bundle = self.root / "custom" / "predict.npz"
        bundle.parent.mkdir()
        bundle.touch()
        alias = self.root / "alias"
        try:
            alias.symlink_to(data, target_is_directory=True)
            has_symlink = True
        except OSError:
            has_symlink = False
        self.assertIs(pipeline.output_path, paths.output_path)
        with self.assertRaisesRegex(ValueError, "sovrapposto"):
            paths.output_path(data, data, allow_existing=True)
        with self.assertRaisesRegex(ValueError, "sovrapposto"):
            paths.output_path(self.root, data, allow_existing=True)
        if has_symlink:
            with self.assertRaisesRegex(ValueError, "sovrapposto"):
                paths.output_path(alias / "out", data)
        with self.assertRaisesRegex(ValueError, "sovrapposto"):
            paths.output_path(bundle.parent, data, bundle, allow_existing=True)
        self.assertIs(main.safe_run_dir, integrated.safe_run_dir)
        with patch.object(integrated, "DATA_DIR", data):
            with self.assertRaisesRegex(ValueError, "directory dei dati"):
                main.safe_run_dir(bundle.parent / "out", bundle)
            if has_symlink:
                with self.assertRaisesRegex(ValueError, "directory dei dati"):
                    main.safe_run_dir(alias / "out", bundle)
            result = main.safe_run_dir(self.root / "results", bundle)
            with self.assertRaises(FileExistsError):
                main.safe_run_dir(result, bundle)
        self.assertTrue(result.is_dir())
        self.assertEqual(paths.output_path(result, data, bundle, allow_existing=True), result)

    def test_device_priority_and_legacy_entrypoints(self):
        self.assertIs(main.select_device, runtime.select_device)
        self.assertIs(orchestrator.get_device, runtime.get_device)
        self.assertIs(orchestrator.set_seed, runtime.set_seed)
        self.assertIs(orchestrator.verify_batch, verify_batch)
        with (patch.object(torch.cuda, "is_available", return_value=True) as cuda,
              patch.object(torch.backends.mps, "is_available", return_value=True) as mps):
            self.assertEqual(runtime.select_device("auto").type, "cuda")
            cuda.return_value = False
            self.assertEqual(runtime.select_device("auto").type, "mps")
            mps.return_value = False
            self.assertEqual(runtime.select_device("auto").type, "cpu")
            for backend in ("cuda", "mps"):
                with self.assertRaisesRegex(RuntimeError, "non disponibile"):
                    runtime.select_device(backend)

    def test_child_disables_mps_fallback_and_preserves_output(self):
        command = ["python", "-m", "fictional_fixture"]
        sink = object()
        self.assertIs(pipeline.run_child, runtime.run_child)
        with (patch.dict(runtime.os.environ, {"PYTORCH_ENABLE_MPS_FALLBACK": "1"}),
              patch.object(runtime.subprocess, "run") as run):
            runtime.run_child(command, self.root, stdout=sink, stderr=runtime.subprocess.STDOUT)
        self.assertEqual(run.call_args.args, (command,))
        self.assertEqual(run.call_args.kwargs["cwd"], self.root)
        self.assertTrue(run.call_args.kwargs["check"])
        self.assertEqual(run.call_args.kwargs["env"]["PYTORCH_ENABLE_MPS_FALLBACK"], "0")
        self.assertIs(run.call_args.kwargs["stdout"], sink)
        self.assertEqual(run.call_args.kwargs["stderr"], runtime.subprocess.STDOUT)
