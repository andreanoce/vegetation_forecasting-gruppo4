import json
import os

import pytest

from src.protocol import session_recovery as recovery

pytestmark = pytest.mark.skipif(
    os.name != "posix", reason="Recovery POSIX"
)


def make_lock(root, host):
    path = root / ".campaign.lock"
    path.write_text(json.dumps({
        "schema": recovery.OWNER_SCHEMA,
        "host": host,
        "pid": 12345,
        "token": "0" * 32,
    }))
    return path


def test_cross_host_requires_explicit_attestation(tmp_path, monkeypatch):
    lock = make_lock(tmp_path, "old-colab")
    monkeypatch.setattr(recovery.socket, "gethostname",
                        lambda: "new-colab")

    with pytest.raises(ValueError, match="Host diverso"):
        recovery.recover_lock(
            tmp_path, lock.name,
            reason="Runtime expired",
            workers_stopped=True,
        )

    assert lock.exists()


def test_cross_host_preserves_evidence(tmp_path, monkeypatch):
    lock = make_lock(tmp_path, "old-colab")
    original_lock = lock.read_bytes()

    monkeypatch.setattr(recovery.socket, "gethostname",
                        lambda: "new-colab")

    def unexpected_pid_check(pid):
        pytest.fail("Cannot check a remote PID locally")

    monkeypatch.setattr(recovery, "process_is_alive",
                        unexpected_pid_check)

    attempt = tmp_path / "M3" / "model" / "attempt_001"
    attempt.mkdir(parents=True)
    state = attempt / "attempt.json"
    state.write_text('{"status": "running"}')
    original_state = state.read_bytes()

    receipt = recovery.recover_lock(
        tmp_path, lock.name,
        reason="Previous VM terminated",
        workers_stopped=True,
        previous_host_stopped=True,
        interrupted=[state],
    )

    record = json.loads(receipt.read_text())

    assert not lock.exists()
    assert record["owner_host"] == "old-colab"
    assert record["recovery_host"] == "new-colab"
    assert record["recovery_mode"] == "cross_host"
    assert record["previous_host_stopped"] is True
    assert (receipt.parent / lock.name).read_bytes() == original_lock
    assert state.read_bytes() == original_state
    assert recovery.interruption_evidence(
        tmp_path, state, lock.name
    )

    state.write_text('{"status": "modified"}')

    with pytest.raises(ValueError, match="Evidenza recovery alterata"):
        recovery.interruption_evidence(
            tmp_path, state, lock.name
        )


def test_local_live_process_remains_protected(tmp_path, monkeypatch):
    lock = make_lock(tmp_path, "local-host")
    monkeypatch.setattr(recovery.socket, "gethostname",
                        lambda: "local-host")
    monkeypatch.setattr(recovery, "process_is_alive",
                        lambda pid: True)

    with pytest.raises(ValueError, match="Processo attivo"):
        recovery.recover_lock(
            tmp_path, lock.name,
            reason="Recovery",
            workers_stopped=True,
            previous_host_stopped=True,
        )

    assert lock.exists()


def test_worker_confirmation_remains_mandatory(tmp_path):
    lock = make_lock(tmp_path, "old-colab")

    with pytest.raises(ValueError):
        recovery.recover_lock(
            tmp_path, lock.name,
            reason="Recovery",
            workers_stopped=False,
            previous_host_stopped=True,
        )

    assert lock.exists()
