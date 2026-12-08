"""Machine learning methods: gradient boosting development model and the learned blend."""
import numpy as np
import pandas as pd
import pytest

from reserving_platform.modelling import blend
from reserving_platform.modelling.methods import (
    bornhuetter_ferguson,
    chain_ladder,
    development_frame,
    project_triangle,
)
from reserving_platform.modelling.ml import (
    DevelopmentModel,
    _features,
    _step_stats,
    _training_pairs,
    development_panel,
    gradient_boosting,
)
from reserving_platform.modelling.triangles import build_triangle

PATTERN = np.array([0.40, 0.65, 0.80, 0.90, 0.95, 0.98, 1.0])    # cumulative share of ultimate by lag
ELR = 0.7
FIRST_AY, VALUATION = 2001, 2007
SMALL_LEAVES = {"min_samples_leaf": 5}


def _fact(n_companies=25, seed=0):
    """Upper triangles (known at VALUATION) with one exact development pattern for every company."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_companies):
        size = rng.uniform(1_000, 20_000)
        for ay in range(FIRST_AY, VALUATION + 1):
            premium = size * (1 + 0.05 * (ay - FIRST_AY))
            for lag in range(1, VALUATION - ay + 2):
                rows.append(dict(lob="wkcomp", grcode=g, accident_year=ay, development_lag=lag,
                                 calendar_year=ay + lag - 1, earned_prem_net=premium,
                                 cum_paid_loss=premium * ELR * PATTERN[lag - 1],
                                 reported_incurred=premium * ELR * min(1.0, PATTERN[lag - 1] + 0.1)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- gradient boosting

def test_panel_steps_and_next_values():
    p = development_panel(_fact(2))
    one = p[(p.grcode == 0) & (p.accident_year == FIRST_AY)].set_index("lag")
    np.testing.assert_allclose(one.last_step_paid.values, ELR * np.diff(PATTERN, prepend=0))
    assert np.isnan(one.next_paid.iloc[-1]) and one.next_paid.iloc[0] == one.paid.iloc[1]


def test_training_features_never_see_their_own_target():
    """Changing a training row's next value must not change that row's own features."""
    panel = development_panel(_fact(5))
    pairs = _training_pairs(panel)
    target = pairs.index[0]

    def feats(prs):
        company, line = _step_stats(prs)
        return _features(prs, company, line, ["wkcomp"], leave_one_out=True)

    changed = pairs.copy()
    changed.loc[target, "next_paid"] *= 50
    before, after = feats(pairs).loc[target], feats(changed).loc[target]
    pd.testing.assert_series_equal(before, after)
    assert not feats(changed).drop(index=target).equals(feats(pairs).drop(index=target))   # others do see it


def test_gradient_boosting_recovers_known_pattern():
    res, paths, _ = gradient_boosting(_fact(), VALUATION, SMALL_LEAVES)
    paid = res[(res.level == "industry") & (res.value_type == "paid")].set_index("accident_year")
    true_ultimate = paid.premium * ELR
    np.testing.assert_allclose(paid.ultimate, true_ultimate, rtol=0.03)
    # oldest accident year is already at the horizon: no reserve
    assert paid.loc[FIRST_AY, "ibnr"] == 0


def test_projection_fills_future_cells_only():
    df = _fact(10)
    _, paths, _ = gradient_boosting(df, VALUATION, SMALL_LEAVES)
    horizon = VALUATION - FIRST_AY + 1
    co = paths[(paths.level == "company") & (paths.value_type == "paid") & (paths.grcode == 0)]
    assert (co.development_lag > VALUATION - co.accident_year + 1).all()
    assert co.development_lag.max() == horizon
    assert len(co) == horizon * (horizon - 1) // 2                  # 6 + 5 + ... + 1 future cells


def test_importance_has_every_feature():
    model = DevelopmentModel(SMALL_LEAVES).fit(development_panel(_fact(10)))
    imp = model.importance(n_repeats=2)
    assert set(imp.value_type) == {"paid", "incurred"}
    assert imp.groupby("value_type").feature.nunique().eq(11).all()


# --------------------------------------------------------------------------- blend

def test_solve_weights_picks_the_accurate_method():
    rng = np.random.default_rng(1)
    y = rng.normal(0.3, 0.1, 200)
    X = np.column_stack([y, y + rng.normal(0, 0.2, 200), rng.normal(0.3, 0.1, 200)])
    w = blend.solve_weights(X, y, np.ones(200), shrinkage=0)
    assert w.sum() == pytest.approx(1) and (w >= 0).all()
    assert w[0] > 0.95


def test_heavy_shrinkage_gives_equal_weights():
    rng = np.random.default_rng(2)
    y = rng.normal(size=100)
    X = np.column_stack([y, rng.normal(size=100)])
    np.testing.assert_allclose(blend.solve_weights(X, y, np.ones(100), shrinkage=1e6), [0.5, 0.5], atol=1e-3)


def test_fit_weights_falls_back_to_line_then_equal():
    rng = np.random.default_rng(3)
    n = 40
    rows = pd.DataFrame({"lob": "a", "value_type": "paid", "age_bucket": ["1"] * n, "premium": 1.0,
                         "actual": rng.normal(size=n)})
    rows["m1"], rows["m2"] = rows.actual, rng.normal(size=n)
    w = blend.fit_weights(rows, ["m1", "m2"], ["a", "b"], ["paid"], min_rows=30, shrinkage=0)
    basis = w.drop_duplicates(["lob", "age_bucket"]).set_index(["lob", "age_bucket"]).basis
    assert basis[("a", "1")] == "age group" and basis[("a", "2")] == "line" and basis[("b", "1")] == "equal"
    assert w.groupby(["lob", "value_type", "age_bucket"]).weight.sum().round(9).eq(1).all()


def test_method_paths_match_project_triangle():
    tri = build_triangle(_fact(2).query("accident_year >= 2004"))
    dev = development_frame(tri["paid"], tri["premium"])
    for res in (chain_ladder(dev), bornhuetter_ferguson(dev, 0.6)):
        one = res[res.grcode == 0]
        expected = project_triangle(one, VALUATION).sort_values(["accident_year", "development_lag"])
        got = blend.method_paths(one, VALUATION).sort_values(["accident_year", "development_lag"])
        np.testing.assert_allclose(got.value.values, expected.value.values)


def test_apply_weights_is_a_weighted_average_and_skips_missing_methods():
    res = pd.DataFrame({
        "level": "company", "lob": "a", "grcode": 1, "value_type": "paid", "accident_year": [2007, 2007, 2006, 2006],
        "method": ["m1", "m2", "m1", "m2"], "latest": [50.0, 50, 80, 80], "premium": 100.0,
        "ultimate": [100.0, 200.0, 90.0, np.nan]})
    weights = pd.DataFrame({"lob": "a", "value_type": "paid", "age_bucket": ["1", "1", "2", "2"],
                            "method": ["m1", "m2", "m1", "m2"], "weight": [0.75, 0.25, 0.5, 0.5]})
    paths = res.assign(development_lag=3, value=res.ultimate)
    out, _ = blend.apply_weights(res, paths, weights, 2007)
    ult = out.set_index("accident_year").ultimate
    assert ult[2007] == pytest.approx(125)          # 0.75 x 100 + 0.25 x 200
    assert ult[2006] == pytest.approx(90)           # m2 missing -> m1 only
    assert (out.method == "ml_blend").all()


def test_fits_when_a_feature_has_no_values():
    """Two accident years only: the company leave-one-out averages are all missing (scikit-learn >= 1.9 cannot bin
    an all-missing feature, so the model holds them constant)."""
    df = _fact(10).query("accident_year >= 2006")
    model = DevelopmentModel(SMALL_LEAVES).fit(development_panel(df))
    assert {"company_step_paid", "company_step_incurred"} == set(model.empty_)   # line averages: other companies
    assert model.X_[model.empty_].eq(0).all().all()
    res, _, _ = gradient_boosting(df, VALUATION, SMALL_LEAVES)
    assert res.ultimate.notna().all()
