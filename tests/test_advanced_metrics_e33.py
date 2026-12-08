
"""E.3.3: synthetic regression tests for advanced metrics."""

import numpy as np
import pytest

from src.evaluation.advanced_metrics import (
    summarize,
    paired_area_bootstrap,
    PROB_KEYS,
)


def population():
    y = np.full((3, 3, 3), 0.25)

    # Target fuori dal supporto docente.
    y[0, 0, 0] = 1.2
    y[0, 0, 1] = -1.2

    # Estremi inclusi.
    y[1, 0, 0] = 1.0
    y[1, 0, 1] = -1.0

    # Intera area esclusa dalla valutazione.
    y[2, :, :] = 1.1

    valid = np.ones_like(y, dtype=bool)
    valid[1, 1, 1] = False
    y[1, 1, 1] = np.nan

    last = np.zeros((3, 3))
    last[0, :] = np.nan

    pred = np.broadcast_to(
        [0.0, 0.125, 0.25],
        (*y.shape, 3),
    ).copy()

    return dict(
        y=y,
        valid=valid,
        last=last,
        pred=pred,
        areas=np.array(["a", "b", "c"]),
        climate=np.array(["Csa", "Dfb", "Dfb"]),
        days=np.tile([5, 11, 35], (3, 1)),
    )


def evaluate(p, pred=None, kind="probabilistic"):
    rows, stats = summarize(
        p["y"],
        p["pred"] if pred is None else pred,
        p["valid"],
        p["last"],
        p["areas"],
        p["climate"],
        p["days"],
        kind,
    )
    indexed = {
        (r["level"], r["group"], r["sub_group"]): r
        for r in rows
    }
    return indexed, stats


def effective_mask(p):
    return (
        p["valid"]
        & np.isfinite(p["y"])
        & (np.abs(p["y"]) <= 1.0)
    )


def test_e33_effective_population():
    p = population()
    rows, stats = evaluate(p)
    r = rows["overall", "all", ""]

    m = effective_mask(p)
    yt = p["y"][m]
    lo, med, hi = p["pred"][m].T

    assert int(m.sum()) == 15
    assert r["n_valid"] == 15
    assert r["n_items"] == 15
    assert r["n_windows"] == 2
    assert r["n_mase_valid"] == 8

    np.testing.assert_allclose(
        r["mae"], np.abs(yt - med).mean()
    )
    np.testing.assert_allclose(
        r["bias_y_minus_pred"], (yt - med).mean()
    )
    np.testing.assert_allclose(
        r["below_q10"], (yt < lo).mean()
    )
    np.testing.assert_allclose(
        r["above_q90"], (yt > hi).mean()
    )

    assert rows["by_area", "c", ""]["n_valid"] == 0
    assert np.isnan(rows["by_area", "c", ""]["mae"])

    for level in ("macro_area", "macro_index"):
        macro = rows[level, "all", ""]
        assert macro["n_items"] == 15
        assert macro["n_valid"] == 15
        assert macro["n_windows"] == 2

    assert rows["macro_area", "all", ""][
        "n_groups_nonempty"
    ] == 2

    counts = {
        r["area"]: r["n_valid"] for r in stats
    }
    assert counts == {"a": 7, "b": 8, "c": 0}


def test_e33_wis_crps_and_bootstrap():
    p = population()
    rows, stats = evaluate(p)
    r = rows["overall", "all", ""]

    m = effective_mask(p)
    y = p["y"][m]
    pred = p["pred"][m]

    q = np.array([0.1, 0.5, 0.9])
    err = y[:, None] - pred
    rho = np.maximum(q * err, (q - 1) * err)

    wis = (2 / 3) * rho.sum(axis=1).mean()

    # Due volte l'integrale trapezoidale del pinball.
    crps = (
        (rho[:, 1:] + rho[:, :-1])
        * np.diff(q)
    ).sum(axis=1).mean()

    np.testing.assert_allclose(r["wis"], wis)
    np.testing.assert_allclose(r["crps"], crps)

    assert not np.isclose(wis, crps)
    assert "crps_quantile_approx" not in r

    n = sum(a["n_valid"] for a in stats)

    np.testing.assert_allclose(
        sum(a["sum_wis"] for a in stats) / n,
        wis,
    )

    np.testing.assert_allclose(
        sum(a["sum_abs"] for a in stats) / n,
        r["mae"],
    )

    candidate_rows, candidate_stats = evaluate(
        p, pred=p["pred"] + 0.1
    )

    for metric in ("mae", "wis"):
        boot = paired_area_bootstrap(
            stats,
            candidate_stats,
            metric,
            reps=32,
            seed=2026,
        )

        assert boot["n_valid"] == 15
        assert boot["n_areas"] == 2

        np.testing.assert_allclose(
            boot["reference_score"], r[metric]
        )
        np.testing.assert_allclose(
            boot["candidate_score"],
            candidate_rows["overall", "all", ""][metric],
        )


def test_e33_point_only_native_and_legacy():
    p = population()

    native = p["pred"][..., 1:2]
    legacy = np.repeat(native, 3, axis=-1)

    rows1, stats1 = evaluate(
        p, pred=native, kind="point_only"
    )

    rows3, stats3 = evaluate(
        p, pred=legacy, kind="point_only"
    )

    assert rows1.keys() == rows3.keys()

    for key in rows1:
        a, b = rows1[key], rows3[key]

        assert a.keys() == b.keys()

        for metric in a:
            if metric in ("level", "group", "sub_group"):
                assert a[metric] == b[metric]
            else:
                np.testing.assert_allclose(
                    a[metric],
                    b[metric],
                    equal_nan=True,
                )

        assert {
            "wis",
            "crps",
            "coverage",
            "interval_width",
            "quantile_crossing_rate",
            "crossing_rate",
        } <= PROB_KEYS

        for metric in PROB_KEYS:
            assert metric in a
            assert np.isnan(a[metric])

    for a, b in zip(stats1, stats3):
        assert a["n_valid"] == b["n_valid"]

        np.testing.assert_allclose(
            a["sum_abs"], b["sum_abs"]
        )

        assert np.isnan(a["sum_wis"])
        assert np.isnan(b["sum_wis"])

    nondegenerate = legacy.copy()
    nondegenerate[..., 2] += 0.1

    with pytest.raises(ValueError):
        evaluate(
            p,
            pred=nondegenerate,
            kind="point_only",
        )


def test_e33_no_eligible_target():
    p = population()
    p["y"][p["valid"]] = 1.1

    rows, stats = evaluate(p)
    r = rows["overall", "all", ""]

    assert r["n_items"] == 0
    assert r["n_valid"] == 0
    assert r["n_windows"] == 0
    assert np.isnan(r["mae"])
    assert np.isnan(r["wis"])

    assert all(a["n_valid"] == 0 for a in stats)
    assert all(a["sum_abs"] == 0 for a in stats)
    assert all(a["sum_wis"] == 0 for a in stats)

    with pytest.raises(ValueError):
        paired_area_bootstrap(stats, stats, "mae")


def test_e33_strict_contract_preserved():
    p = population()

    # Un target dichiarato valido non puo' essere NaN.
    p["valid"][1, 1, 1] = True

    with pytest.raises(ValueError):
        evaluate(p)

    p = population()

    # Il filtro raw non deve nascondere crossing
    # su un target successivamente escluso.
    p["pred"][0, 0, 0, 0] = 10.0

    with pytest.raises(ValueError):
        evaluate(p)
