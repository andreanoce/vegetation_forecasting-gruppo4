from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from src.core.artifacts import read_json, write_json, sha256
from src.protocol import campaign, final_protocol as f
from src.protocol import final_workflow as workflow
from src.modeling.calibration import scale_intervals
from src.scripts import interactive as ui


def protocol(tmp_path):
    p = ui.percorsi(tmp_path.resolve())
    p["campagna"].mkdir()
    write_json(p["campagna"] / "campaign.json", {})

    for stage in ui.STAGES:
        folder = p["campagna"] / stage
        folder.mkdir()
        write_json(folder / "stage.json", {})

    return p


def test_missing_summary_detected(tmp_path):
    p = protocol(tmp_path)
    assert ui.prossimo_passo(
        p, {"smoke": False}
    ) == "complete-summary"


def test_summary_completion_does_not_execute_training(
        tmp_path, monkeypatch):
    root = tmp_path.resolve()
    c = {"debug": False}
    plan = {}
    evidence = object()

    monkeypatch.setattr(campaign, "open_campaign",
                        Mock(return_value=(c, plan)))
    monkeypatch.setattr(campaign, "Evidence",
                        Mock(return_value=evidence))

    walk = Mock(return_value=({}, []))
    complete = Mock()
    monkeypatch.setattr(campaign, "walk", walk)
    monkeypatch.setattr(campaign, "complete", complete)

    campaign.execute(SimpleNamespace(
        mode="complete-summary", run_dir=root
    ))

    walk.assert_called_once_with(root, c, plan, evidence)
    complete.assert_called_once_with(
        root, c, plan, evidence, {}, [], write=True
    )


def test_atomic_freeze_publication(tmp_path):
    staging = tmp_path / "staging"
    staging.mkdir()
    target = tmp_path / "freeze"

    path, digest = workflow.publish_selection(
        staging, target, {"fixture": True}
    )

    assert not staging.exists()
    assert path == target / "selection.json"
    assert sha256(path) == digest
    assert (target / "selection.sha256").read_text() == digest + "\n"


def test_partial_freeze_not_published(tmp_path, monkeypatch):
    staging = tmp_path / "staging"
    staging.mkdir()
    target = tmp_path / "freeze"

    monkeypatch.setattr(
        workflow, "write_bytes_atomic",
        Mock(side_effect=OSError("interruption"))
    )

    with pytest.raises(OSError):
        workflow.publish_selection(staging, target, {})

    assert not target.exists()
    assert staging.exists()


def approved_protocol(tmp_path):
    p = protocol(tmp_path)
    write_json(p["campagna"] / "campaign_summary.json", {})
    p["approval"].parent.mkdir()
    write_json(p["approval"], {
        "decision": "approve_selection_freeze"
    })
    p["freeze"].mkdir()
    write_json(p["freeze"] / "selection.json", {})
    return p


def test_incomplete_freeze_stops_launcher(tmp_path):
    p = approved_protocol(tmp_path)
    assert ui.prossimo_passo(
        p, {"smoke": False}
    ) == "attesa-freeze"


def test_calibration_without_completion_stops_launcher(tmp_path):
    p = approved_protocol(tmp_path)
    selection = p["freeze"] / "selection.json"
    digest = sha256(selection)
    (p["freeze"] / "selection.sha256").write_text(digest)

    p["calibrazione"].mkdir()
    write_json(p["freeze"] / "calibration_started.json", {
        "selection_sha256": digest,
        "calibration_dir": str(p["calibrazione"]),
    })

    assert ui.prossimo_passo(
        p, {"smoke": False}
    ) == "attesa-calibrazione"


def calibration_fixture(tmp_path, status):
    root = tmp_path.resolve()
    freeze = root / "freeze"
    freeze.mkdir()
    sp = freeze / "selection.json"
    write_json(sp, {})
    digest = sha256(sp)

    first = workflow.begin_calibration_attempt(
        sp, digest, root / "calibrazione"
    )

    write_json(first / "session.json", dict(
        schema=f.CALIBRATION_SESSION_SCHEMA,
        status=status,
        selection_sha256=digest,
        **f.frozen_metric_identity()
    ))

    return sp, digest, first


def test_calibration_retry_requires_confirmation(tmp_path):
    sp, digest, first = calibration_fixture(tmp_path, "failed")
    marker = sp.parent / "calibration_started.json"
    before = marker.read_bytes()

    with pytest.raises(ValueError):
        workflow.begin_calibration_attempt(
            sp, digest, first.parent / "calibrazione_retry",
            retry_reason="Runtime expired"
        )

    assert marker.read_bytes() == before


def test_calibration_retry_preserves_previous_attempt(tmp_path):
    sp, digest, first = calibration_fixture(tmp_path, "failed")
    original = (first / "session.json").read_bytes()
    marker = sp.parent / "calibration_started.json"
    original_marker = marker.read_bytes()

    second = workflow.begin_calibration_attempt(
        sp, digest, first.parent / "calibrazione_retry",
        retry_reason="Runtime expired",
        workers_stopped=True,
    )

    record = read_json(marker)
    assert record["calibration_dir"] == str(second)
    assert (first / "session.json").read_bytes() == original

    archives = list(
        (sp.parent / "calibration_recovery").glob(
            "*/calibration_started.json"
        )
    )
    assert len(archives) == 1
    assert archives[0].read_bytes() == original_marker
    f.check_external(record["recovery_inputs"])


def test_completed_calibration_cannot_be_retried(tmp_path):
    sp, digest, first = calibration_fixture(tmp_path, "completed")

    with pytest.raises(ValueError, match="completato"):
        workflow.begin_calibration_attempt(
            sp, digest, first.parent / "calibrazione_retry",
            retry_reason="Retry",
            workers_stopped=True,
        )


def predictions():
    raw = np.broadcast_to(
        np.array([0.2, 0.5, 0.8], dtype=np.float32),
        (2, 3, 3, 3),
    ).copy()
    factors = [1.1, 0.9, 1.2]
    expected = scale_intervals(
        torch.as_tensor(raw), factors
    ).numpy()
    return raw, factors, expected


def test_calibration_accepts_float_rounding():
    raw, factors, expected = predictions()
    replay = np.nextafter(expected, np.float32(np.inf))

    result = workflow.verified_calibrated_prediction(
        raw, replay, factors, "cpu"
    )

    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(result[..., 1], raw[..., 1])


def test_calibration_rejects_meaningful_error():
    raw, factors, expected = predictions()

    with pytest.raises(ValueError, match="incoerente"):
        workflow.verified_calibrated_prediction(
            raw, expected + 0.01, factors, "cpu"
        )


def test_retry_stops_if_final_digest_exists(tmp_path):
    sp, digest, first = calibration_fixture(tmp_path, "running")
    marker = sp.parent / "calibration_started.json"
    before = marker.read_bytes()

    (first / "final.sha256").write_text("0" * 64)

    with pytest.raises(ValueError, match="Digest finale"):
        workflow.begin_calibration_attempt(
            sp, digest, first.parent / "calibrazione_retry",
            retry_reason="Runtime expired",
            workers_stopped=True,
        )

    assert marker.read_bytes() == before
