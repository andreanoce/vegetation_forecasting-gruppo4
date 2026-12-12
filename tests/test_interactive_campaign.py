"""Regression tests for the interactive launcher; no training or real data."""
from unittest.mock import Mock, call

from src.scripts import interactive as ui


def test_automatic_stage_keeps_wis_and_lock_checks(tmp_path, monkeypatch):
    p = {"campagna": tmp_path}
    wis = Mock()
    lock = Mock(return_value=True)
    prompt = Mock()
    launch = Mock(return_value=True)
    monkeypatch.setattr(ui, "ensure_wis_ratification", wis)
    monkeypatch.setattr(ui, "controlla_lock", lock)
    monkeypatch.setattr(ui, "si_no", prompt)
    monkeypatch.setattr(ui, "lancia", launch)
    assert ui.passo_stage(p, {}, "M2", automatico=True)
    wis.assert_called_once_with(tmp_path)
    lock.assert_called_once_with(p)
    prompt.assert_not_called()
    launch.assert_called_once_with("run_campaign.py", "run", "--run-dir", tmp_path,
                                   "--stage", "M2", "--execute-scientific")
    wis.side_effect = ValueError("Ratifica mancante")
    launch.reset_mock()
    assert not ui.passo_stage(p, {}, "M3", automatico=True)
    launch.assert_not_called()


def test_single_stage_still_requires_confirmation(tmp_path, monkeypatch):
    monkeypatch.setattr(ui, "ensure_wis_ratification", Mock())
    monkeypatch.setattr(ui, "controlla_lock", Mock(return_value=True))
    prompt = Mock(return_value=False)
    launch = Mock(return_value=True)
    monkeypatch.setattr(ui, "si_no", prompt)
    monkeypatch.setattr(ui, "lancia", launch)
    assert not ui.passo_stage({"campagna": tmp_path}, {}, "M1")
    prompt.assert_called_once()
    launch.assert_not_called()


def test_retry_requires_technical_reason(tmp_path, monkeypatch):
    (tmp_path / "M2").mkdir()
    monkeypatch.setattr(ui, "ensure_wis_ratification", Mock())
    monkeypatch.setattr(ui, "controlla_lock", Mock(return_value=True))
    monkeypatch.setattr("builtins.input", Mock(return_value=""))
    launch = Mock(return_value=True)
    monkeypatch.setattr(ui, "lancia", launch)
    assert not ui.passo_stage({"campagna": tmp_path}, {}, "M2", automatico=True)
    launch.assert_not_called()


def test_automatic_campaign_confirms_once_and_stops_before_freeze(monkeypatch):
    p, cfg = {}, {"smoke": False}
    stages = ["M1", "M2", "M3", "M4", "approval-template"]
    monkeypatch.setattr(ui, "apri_protocollo", Mock(return_value=(p, cfg)))
    monkeypatch.setattr(ui, "prossimo_passo", Mock(side_effect=[*stages, "attesa-approvazione"]))
    monkeypatch.setattr(ui, "stampa_stato", Mock())
    menu = Mock(return_value=1)
    prompt = Mock(return_value=True)
    run = Mock(side_effect=lambda p, cfg, step, **kw: step != "approval-template")
    instructions = Mock()
    monkeypatch.setattr(ui, "scegli", menu)
    monkeypatch.setattr(ui, "si_no", prompt)
    monkeypatch.setattr(ui, "esegui_passo", run)
    monkeypatch.setattr(ui, "istruzioni_approvazione", instructions)
    ui.protocollo_completo()
    menu.assert_called_once()
    prompt.assert_called_once()
    assert run.call_args_list == [call(p, cfg, s, automatico=True) for s in stages]
    instructions.assert_called_once_with(p)


def test_declining_automatic_campaign_does_not_train(monkeypatch):
    monkeypatch.setattr(ui, "apri_protocollo", Mock(return_value=({}, {"smoke": False})))
    monkeypatch.setattr(ui, "prossimo_passo", Mock(return_value="M1"))
    monkeypatch.setattr(ui, "stampa_stato", Mock())
    monkeypatch.setattr(ui, "scegli", Mock(return_value=1))
    monkeypatch.setattr(ui, "si_no", Mock(return_value=False))
    run = Mock()
    monkeypatch.setattr(ui, "esegui_passo", run)
    ui.protocollo_completo()
    run.assert_not_called()


def test_official_evaluation_is_not_a_step(tmp_path, monkeypatch):
    launch = Mock(return_value=True)
    monkeypatch.setattr(ui, "lancia", launch)
    assert not ui.esegui_passo({"calibrazione": tmp_path}, {}, "evaluate", automatico=True)
    launch.assert_not_called()


def _protocollo_calibrato(tmp_path):
    p = ui.percorsi(tmp_path)
    for d in (p["freeze"], p["calibrazione"]):
        d.mkdir(parents=True)
    for name in ("cnn_grud.pt", "tsmixer.pt"):
        (p["freeze"] / name).write_bytes(b"x")
        (p["calibrazione"] / name.replace(".pt", "_calibrated.pt")).write_bytes(b"y")
    (p["calibrazione"] / "ensemble_calibration.json").write_text("{}", encoding="utf-8")
    return p


def test_end_of_campaign_exit_runs_nothing(tmp_path, monkeypatch):
    p = _protocollo_calibrato(tmp_path)
    launch = Mock(return_value=True)
    monkeypatch.setattr(ui, "lancia", launch)
    monkeypatch.setattr(ui, "scegli", Mock(return_value=-1))
    monkeypatch.setattr(ui, "CHECKPOINT_FINALI", tmp_path / "checkpoints_finali")
    ui.fine_campagna(p)
    launch.assert_not_called()
    assert not (tmp_path / "checkpoints_finali").exists()


def test_end_of_campaign_tests_use_run_evaluation(tmp_path, monkeypatch):
    p = _protocollo_calibrato(tmp_path)
    dest = tmp_path / "checkpoints_finali"
    launch = Mock(return_value=True)
    monkeypatch.setattr(ui, "lancia", launch)
    monkeypatch.setattr(ui, "scegli", Mock(side_effect=[0, -1]))  # run_evaluation si, ufficiali no
    monkeypatch.setattr(ui, "CHECKPOINT_FINALI", dest)
    ui.fine_campagna(p)
    assert sorted(f.name for f in dest.iterdir()) == ["cnn_grud.pt", "cnn_grud_calibrated.pt", "ensemble_calibration.json",
                                                    "tsmixer.pt", "tsmixer_calibrated.pt"]
    launch.assert_called_once_with("run_evaluation.py", "--checkpoint-dir", dest)


def test_official_tests_are_a_separate_choice(tmp_path, monkeypatch):
    p = _protocollo_calibrato(tmp_path)
    (p["calibrazione"] / "final.sha256").write_text("abc\n", encoding="utf-8")
    launch = Mock(return_value=True)
    confirm = Mock(return_value=True)
    monkeypatch.setattr(ui, "lancia", launch)
    monkeypatch.setattr(ui, "si_no", confirm)
    monkeypatch.setattr(ui, "mostra_risultati_ufficiali", Mock())
    monkeypatch.setattr(ui, "scegli", Mock(side_effect=[-1, 0]))  # salta run_evaluation, fa gli ufficiali
    ui.fine_campagna(p)
    confirm.assert_called_once()
    launch.assert_called_once_with("-m", "src.scripts.final_protocol", "evaluate",
                                   "--manifest", p["calibrazione"] / "final.json",
                                   "--sha256", "abc", "--execute-official")


def test_official_tests_need_confirmation(tmp_path, monkeypatch):
    p = _protocollo_calibrato(tmp_path)
    launch = Mock(return_value=True)
    monkeypatch.setattr(ui, "lancia", launch)
    monkeypatch.setattr(ui, "si_no", Mock(return_value=False))
    monkeypatch.setattr(ui, "scegli", Mock(side_effect=[-1, 0]))
    ui.fine_campagna(p)
    launch.assert_not_called()
