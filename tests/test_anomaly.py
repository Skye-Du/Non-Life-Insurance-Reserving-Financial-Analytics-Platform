"""Close-pack anomaly detection: features, robust scaling, Isolation Forest flags and explanations."""
import numpy as np
import pandas as pd
import pytest

from reserving_platform.close.anomaly import (
    FEATURES,
    anomaly_exceptions,
    robust_z,
    score_companies,
    triangle_features,
)

CFG = {"share_flagged": 0.05, "min_abs_z": 2.0, "max_drivers": 3, "n_estimators": 200}


def _features(n_per_line=60, seed=0):
    """Ordinary companies in two lines; line b is twice as volatile as line a."""
    rng = np.random.default_rng(seed)
    rows = []
    for lob, vol in (("a", 1.0), ("b", 2.0)):
        for g in range(n_per_line):
            row = {"lob": lob, "grcode": g, "opening_reserve": 10_000.0}
            for f in FEATURES:
                row[f] = rng.normal(0, 0.03 * vol) if f != "negative_paid" else 0.0
            rows.append(row)
    return pd.DataFrame(rows)


def test_planted_anomaly_is_ranked_first_and_explained():
    feats = _features()
    odd = (feats.lob == "a") & (feats.grcode == 7)
    feats.loc[odd, ["premium_change", "ibnr_share_shift"]] = [3.0, -0.4]     # premium x4, IBNR released
    out = score_companies(feats, materiality=5_000, cfg=CFG)
    top = out.iloc[0]
    assert (top.lob, top.grcode, top["rank"]) == ("a", 7, 1) and top.flagged
    assert "Premium change +300.0%" in top.drivers and "IBNR share of reserve shift -40.0 pts" in top.drivers
    assert out.flagged.sum() == 6                                   # 5% of 120 material companies, rounded up


def test_only_material_companies_are_flagged():
    feats = _features()
    odd = (feats.lob == "a") & (feats.grcode == 7)
    feats.loc[odd, "premium_change"] = 5.0
    feats.loc[odd, "opening_reserve"] = 100.0                       # below materiality
    out = score_companies(feats, materiality=5_000, cfg=CFG)
    small = out[(out.lob == "a") & (out.grcode == 7)].iloc[0]
    assert not small.flagged and pd.isna(small["rank"])


def test_robust_z_is_per_line_and_resists_outliers():
    X = pd.DataFrame({"x": [1.0, 2, 3, 4, 1000, 10, 20, 30, 40, 50]})
    groups = pd.Series(["a"] * 5 + ["b"] * 5)
    z = robust_z(X, groups).x
    assert z[2] == 0 and z[7] == 0                                  # each line's median scores 0
    assert z[4] == 10                                               # extreme value capped, scale not inflated
    assert z[9] == pytest.approx(20 / (10 * 1.4826))                # line b uses its own spread


def test_min_scale_stops_tiny_moves_looking_extreme():
    X = pd.DataFrame({"x": [0.0] * 9 + [0.005]})
    groups = pd.Series(["a"] * 10)
    assert robust_z(X, groups).x.iloc[-1] == 10                     # MAD = 0: any move is "extreme"
    assert robust_z(X, groups, {"x": 0.02}).x.iloc[-1] == pytest.approx(0.25)


def _cells(close_year=2007, paid_drop=False, extra_future=False):
    rows = []
    for ay in range(2003, close_year + 2 if extra_future else close_year + 1):
        for lag in range(1, 11):
            cy = ay + lag - 1
            if cy > close_year + (1 if extra_future else 0):
                continue
            paid = 100 * lag * (0.5 if paid_drop and ay == 2004 and cy == close_year else 1)
            rows.append(dict(lob="a", grcode=1, accident_year=ay, development_lag=lag, calendar_year=cy,
                             cum_paid_loss=paid, reported_incurred=200 * lag, bulk_ibnr=50,
                             incurred_loss=200 * lag + 50, earned_prem_net=1000))
    return pd.DataFrame(rows)


def test_triangle_features_steady_company_is_quiet():
    f = triangle_features(_cells(), 2007).iloc[0]
    assert f.premium_change == 0 and f.negative_paid == 0 and f.ibnr_share_shift == pytest.approx(0, abs=0.05)


def test_triangle_features_detects_falling_paid():
    f = triangle_features(_cells(paid_drop=True), 2007).iloc[0]
    assert f.negative_paid == pytest.approx(1 / 4)                  # 1 of the 4 prior accident years


def test_triangle_features_ignore_cells_after_the_close():
    base = triangle_features(_cells(), 2007)
    with_future = triangle_features(_cells(extra_future=True).query("calendar_year <= 2007"), 2007)
    pd.testing.assert_frame_equal(base, with_future)


def test_anomaly_exceptions_rows():
    out = score_companies(_features(), materiality=5_000, cfg=CFG)
    rows = anomaly_exceptions(out.assign(n_material=int(out.material.sum())))
    assert len(rows) == out.flagged.sum()
    assert all(r["rule"] == "ANOMALY" and r["severity"] == "medium" for r in rows)
    assert rows[0]["message"].startswith("Unusual pattern of movements (anomaly rank 1 of 120)")
