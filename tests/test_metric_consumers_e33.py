"""E.3.3: synthetic consumer regressions; no fit, no real dataset, no official split."""
from __future__ import annotations

import hashlib
import importlib.util
import os
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from src.scripts.pipeline import check_prediction, read_json
from src.evaluation.baselines import DeterministicPersistenceBaseline
from src.evaluation.evaluator import evaluate_model, save_evaluation_results, build_comparison_table
from src.evaluation.report_schema import METRIC_SCHEMA, metric_inputs
from src.evaluation import plots


class Fixed:
    output_is_normalized = False

    def __init__(self, pred):
        self.pred = torch.as_tensor(pred, dtype=torch.float32)

    def __call__(self, batch):
        return self.pred


def batch():
    y = np.full((2,3,3), .25, dtype=np.float32)
    y[0,0,0] = 1.25
    y[0,0,1] = -1.25
    y[1,0,0] = 1.0
    y[1,0,1] = -1.0
    valid = np.ones_like(y, bool)
    valid[1,2,2] = False
    y[1,2,2] = np.nan
    last = np.array([[np.nan, 0., 0.], [0., 0., 0.]], np.float32)
    return dict(target_raw=torch.as_tensor(y), target_valid=torch.as_tensor(valid),
                has_target=torch.ones(2,dtype=torch.bool),
                last_clear_target_raw=torch.as_tensor(last),
                climate_idx=torch.zeros(2,dtype=torch.int64),
                is_spatial_val=torch.tensor([True,False]),
                sample_ids=["fixture:0", "fixture:1"])


def expected_ids(b):
    digest = hashlib.sha256("".join(i+"\n" for i in b["sample_ids"]).encode()).hexdigest()
    return dict(n_windows=len(b["sample_ids"]), ids_sha256=digest)


def fixed_report(b, kind, native=False):
    pred = np.broadcast_to([0., .125, .25], (2,3,3,3)).copy()
    if kind == "point_only":
        pred = pred[...,1:2]
        if not native:
            pred = np.repeat(pred, 3, axis=-1)
    q = (.5,) if native else (.1,.5,.9)
    return evaluate_model(Fixed(pred), [b], model_name="fixture",
                          forecast_kind=kind, quantiles=q,
                          return_predictions=True, device="cpu")


@pytest.mark.parametrize("kind,native", [
    ("probabilistic",False), ("point_only",False), ("point_only",True)
])
def test_e33_evaluator_export_and_independent_verification(tmp_path, kind, native):
    b = batch()
    report = fixed_report(b, kind, native)
    assert report["metadata"]["metric_schema"] == METRIC_SCHEMA
    assert report["metadata"]["forecast_kind"] == kind
    assert report["overall"]["n_valid"] == 15
    assert report["overall"]["n_items"] == 15
    assert report["overall"]["n_mase_valid"] == 13
    paths = save_evaluation_results(report,tmp_path,save_predictions=True)
    parsed = read_json(paths["json"])
    check_prediction(paths["predictions"],expected_ids(b),parsed,allow_legacy=False)
    table = build_comparison_table([parsed])
    assert table.loc[0,"metric_schema"] == METRIC_SCHEMA
    if kind == "point_only":
        assert report["quantiles"] == [.5]
        assert "crps" not in parsed["overall"]
        assert "wis" not in parsed["overall"]
        assert "crossing_rate" not in parsed["overall"]
        assert parsed["prediction_diagnostics"]["quantile_crossing_rate"] is None
        assert np.isnan(table.loc[0,"wis"])
    else:
        assert report["quantiles"] == [.1,.5,.9]
        assert not np.isclose(parsed["overall"]["crps"], parsed["overall"]["wis"])

    for metric in ("mase","relmae_persistence","mae","n_items"):
        bad = deepcopy(parsed)
        bad["overall"][metric] += 1
        with pytest.raises(ValueError):
            check_prediction(paths["predictions"],expected_ids(b),bad,allow_legacy=False)
    bad = deepcopy(parsed)
    bad["by_target"]["NDVI"]["mae"] += 1
    with pytest.raises(ValueError):
        check_prediction(paths["predictions"],expected_ids(b),bad,allow_legacy=False)
    bad = deepcopy(parsed)
    bad["macro_overall"]["mae"] += 1
    with pytest.raises(ValueError):
        check_prediction(paths["predictions"],expected_ids(b),bad,allow_legacy=False)
    bad = deepcopy(parsed)
    if kind == "probabilistic":
        bad["overall"]["wis"] = bad["overall"]["crps"]
    else:
        bad["overall"]["wis"] = 0.
    with pytest.raises(ValueError):
        check_prediction(paths["predictions"],expected_ids(b),bad,allow_legacy=False)
    bad = deepcopy(parsed)
    del bad["metadata"]["metric_schema"]
    with pytest.raises(ValueError):
        check_prediction(paths["predictions"],expected_ids(b),bad)


def test_e33_legacy_readonly_not_current(tmp_path):
    b = batch()
    report = fixed_report(b,"probabilistic")
    paths = save_evaluation_results(report,tmp_path,save_predictions=True)
    bundle = report["predictions"]
    m = bundle["target_valid"]
    y = bundle["y_true"][m].astype(np.float64)
    p = bundle["y_pred"][m].astype(np.float64)
    q = np.array([.1,.5,.9])
    err = y[:,None]-p
    legacy_wis = float(2*np.maximum(q*err,(q-1)*err).mean())
    legacy = dict(overall=dict(
        mae=float(np.abs(err[:,1]).mean()), rmse=float(np.sqrt((err[:,1]**2).mean())),
        crps_quantile_approx=legacy_wis, crps=legacy_wis,
        picp=float(((y>=p[:,0])&(y<=p[:,2])).mean()),
        mpiw=float((p[:,2]-p[:,0]).mean())), metadata=dict(model_name="old"))
    before = paths["predictions"].read_bytes()
    check_prediction(paths["predictions"],expected_ids(b),legacy)
    assert paths["predictions"].read_bytes() == before
    with pytest.raises(ValueError):
        check_prediction(paths["predictions"],expected_ids(b),legacy,allow_legacy=False)
    with pytest.raises(ValueError):
        build_comparison_table([legacy, report])
    with pytest.raises(ValueError):
        save_evaluation_results(legacy,tmp_path/"old")


@pytest.mark.parametrize("kind", ["point_only","probabilistic"])
def test_e33_empty_effective_support(tmp_path,kind):
    b = batch()
    b["target_raw"][b["target_valid"]] = 1.5
    report = fixed_report(b,kind)
    paths = save_evaluation_results(report,tmp_path,save_predictions=True)
    parsed = read_json(paths["json"])
    assert parsed["overall"]["n_valid"] == 0
    assert parsed["overall"]["mae"] is None
    check_prediction(paths["predictions"],expected_ids(b),parsed,allow_legacy=False)


def test_e33_point_only_plot_adapter(tmp_path):
    report = fixed_report(batch(),"point_only")
    with (patch.object(plots,"plot_horizon_degradation",return_value=None) as horizon,
          patch.object(plots,"plot_climate_breakdown",return_value=None),
          patch.object(plots,"plot_calibration_summary") as calibration,
          patch.object(plots,"plot_reliability_diagram") as reliability,
          patch.object(plots,"plot_forecast_examples",return_value=None) as examples):
        plots.generate_all_report_plots(report,tmp_path)
    assert [c.kwargs["metric"] for c in horizon.call_args_list] == ["rmse"]
    calibration.assert_not_called()
    reliability.assert_not_called()
    assert examples.call_args.kwargs["y_pred"].shape[-1] == 1
    assert examples.call_args.kwargs["quantiles"] == (.5,)
    bad = report["predictions"]["y_pred"].copy()
    bad[...,2] += .125
    with pytest.raises(ValueError):
        metric_inputs(bad,"point_only")


def test_e33_raw_anchor_real_preprocessor_ridge_and_oracle():
    from src.config import FEATURE_NAMES
    from src.preprocessing.scaler import ArcsinhScaler
    from src.preprocessing.preprocessing import preprocess_window
    from src.preprocessing.dataset import collate_greenearthnet
    from src.evaluation.ridge import window_features
    from src.scripts.run_advanced_evaluation import population_from_dataset

    teacher_path = Path(os.environ.get("TEACHER_METRICS_PATH", Path(__file__).resolve().parents[1] / "src/evaluation/metrics.py")).resolve()
    assert hashlib.sha256(teacher_path.read_bytes()).hexdigest() == (
        "c22102d45fff2e384181b17fc8e943b216e120d2193acd3b41f52dee5bc8f9ad"
    )
    spec = importlib.util.spec_from_file_location("teacher_e33", teacher_path)
    teacher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(teacher)

    scaler = ArcsinhScaler()
    h = np.tile(scaler.feature_mean, (7,1)).astype(np.float32)
    h[:,18:] = np.nan
    h[[0,2,4],18:] = [[.3,.4,.2],[.4,.45,.3],[.5,.5,.35]]
    h[4,18] = np.nan
    h[:,20] = np.nan
    f = np.tile(scaler.feature_mean, (5,1)).astype(np.float32)
    f[:,18:] = np.nan
    target = np.tile([.55,.52,.4], (3,1)).astype(np.float32)
    pos = np.array([0,2,4],dtype=np.int64)
    hm, fm = ~np.isfinite(h), ~np.isfinite(f)
    names = list(FEATURE_NAMES)
    assert [names.index(f"target_history_{v}") for v in teacher.TARGET_NAMES] == [18,19,20]
    anchor = teacher.last_observation([h],[hm],names)
    np.testing.assert_allclose(anchor, [[.4,.5,np.nan]],equal_nan=True)

    sample = preprocess_window(h,f,target,pos,"Cfb",scaler)
    sample["is_spatial_val"] = False
    b = collate_greenearthnet([sample])
    b["sample_ids"] = ["anchor:0"]
    np.testing.assert_allclose(b["last_clear_target_raw"].cpu().numpy(),anchor,equal_nan=True)
    _, ridge_anchor = window_features(h,f,hm,fm,pos)
    np.testing.assert_allclose(ridge_anchor,anchor[0],equal_nan=True)

    hdates = np.datetime64("2018-01-01")+np.arange(7).astype("timedelta64[D]")
    tdates = hdates[-1]+(pos+1).astype("timedelta64[D]")
    w = SimpleNamespace(has_target=True,history=h,history_mask=hm,target=target,
                        target_mask=~np.isfinite(target),history_dates=hdates,target_dates=tdates,positions=pos)
    root = SimpleNamespace(split="train_val",_windows=[w],area=["a"],climate=["Cfb"],sample_ids=["anchor:0"])
    with (patch("src.preprocessing.contracts.dataset_indices",return_value=(root,[0])),
          patch("src.preprocessing.contracts.dataset_provenance",return_value={"split":"train_val"})):
        pop = population_from_dataset(root)
    np.testing.assert_allclose(pop["last"],anchor,equal_nan=True)

    model = DeterministicPersistenceBaseline(fallback_values=scaler.target_mean)
    report = evaluate_model(model,[b],return_predictions=True,device="cpu")
    np.testing.assert_allclose(report["predictions"]["last_clear_target_raw"],anchor,equal_nan=True)
    assert np.isfinite(report["predictions"]["y_pred"]).all()
    assert report["overall"]["n_mase_valid"] == 6
    assert report["overall"]["relmae_persistence"] == pytest.approx(1.0)
    assert report["by_target"]["EVI"]["n_mase_valid"] == 0
    assert np.isnan(report["by_target"]["EVI"]["mase"])
    assert "wis" not in report["overall"]


def test_e33_campaign_version_gate(tmp_path):
    from src.protocol import campaign as runner
    from src.scripts.pipeline import write_json
    from src.protocol import final_protocol as final
    write_json(tmp_path/"campaign.json",{"schema":"greenearthnet.campaign.v1"})
    with patch.object(runner,"plan",return_value={}):
        with pytest.raises(ValueError,match="incompatibile"):
            runner.open_campaign(tmp_path)
    # E.3.4 migra il gate finale; l'uguaglianza di schema non e' approvazione.
    assert runner.SUMMARY_SCHEMA == final.CAMPAIGN_SCHEMA
    summary_path=tmp_path/runner.SUMMARY
    current=dict(schema=runner.SUMMARY_SCHEMA,metric_schema=final.METRIC_SCHEMA,
                 finalists={"cnn_grud":{},"gru_compact":{}})
    legacy=dict(current,schema=final.LEGACY_CAMPAIGN_SCHEMA)
    write_json(summary_path,legacy)
    with patch.object(runner,"verify_completed_campaign",return_value=legacy):
        with pytest.raises(ValueError,match="Final Protocol"):
            runner.approval_template(tmp_path,tmp_path/"approval.json")
    assert not (tmp_path/"approval.json").exists()
    write_json(summary_path,current)
    with patch.object(runner,"verify_completed_campaign",return_value=current):
        path=tmp_path/"approval.json"
        runner.approval_template(tmp_path,path)
        from src.scripts.pipeline import read_json
        approval=read_json(path)
        assert approval["schema"]==final.APPROVAL_SCHEMA
        assert approval["decision"]=="pending_group_review"
        assert approval["wis_support_ratified"] is False
        assert approval["conventions_confirmed"] is False
        assert approval["approved_by"]==[]
        with pytest.raises(ValueError):
            final.read_approval(path,{})
        original=path.read_bytes()
        with pytest.raises(ValueError):
            runner.approval_template(tmp_path,path)
        assert path.read_bytes()==original
