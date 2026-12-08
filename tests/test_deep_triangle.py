"""DeepTriangle: data preparation (no PyTorch needed) and a small training run (skipped without PyTorch)."""
import numpy as np
import pandas as pd
import pytest

from reserving_platform.modelling.deep_triangle import development_arrays, torch_available, training_samples

PATTERN = np.array([0.40, 0.65, 0.80, 0.90, 0.95, 0.98, 1.0])    # cumulative paid share of ultimate
ELR, FIRST_AY, VALUATION = 0.7, 2001, 2007
TINY = dict(hidden=8, company_dim=2, lob_dim=1, head=8, epochs=300, patience=30, batch_size=64, n_models=2,
            learning_rate=1e-2)


def _fact(n_companies=12, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_companies):
        size = rng.uniform(1_000, 20_000)
        for ay in range(FIRST_AY, VALUATION + 1):
            premium = size * (1 + 0.05 * (ay - FIRST_AY))
            for lag in range(1, VALUATION - ay + 2):
                paid = premium * ELR * PATTERN[lag - 1]
                rows.append(dict(lob="wkcomp", grcode=g, accident_year=ay, development_lag=lag,
                                 calendar_year=ay + lag - 1, earned_prem_net=premium, cum_paid_loss=paid,
                                 reported_incurred=paid + premium * ELR * (1 - PATTERN[lag - 1]) * 0.5))
    return pd.DataFrame(rows)


def test_development_arrays_are_incremental_ratios_with_unknown_cells_missing():
    arr = development_arrays(_fact(1), VALUATION)
    first = arr["rows"].index[arr["rows"].accident_year == FIRST_AY][0]
    np.testing.assert_allclose(arr["paid"][first], ELR * np.diff(PATTERN, prepend=0))
    np.testing.assert_allclose(arr["case"][first], ELR * (1 - PATTERN) * 0.5)
    last = arr["rows"].index[arr["rows"].accident_year == VALUATION][0]
    assert arr["age"][last] == 1 and np.isnan(arr["paid"][last, 1:]).all()


def test_training_samples_cut_every_accident_year_at_every_observed_age():
    arr = development_arrays(_fact(2), VALUATION)
    s = training_samples(arr, clip=5)
    assert len(s["x"]) == 2 * sum(age - 1 for age in range(1, 8))     # 2 companies x 21 cuts
    i = int(np.flatnonzero((s["length"] == 2) & (s["mask"].sum(1) == 5))[0])   # oldest year cut at age 2
    assert (s["x"][i, 2:] == 0).all()                                # nothing after the cut is visible
    np.testing.assert_allclose(s["y"][i, :5, 0], ELR * np.diff(PATTERN)[1:], rtol=1e-6)
    assert (s["y"][i, 5:] == 0).all() and (s["mask"][i, 5:] == 0).all()


@pytest.mark.skipif(not torch_available(), reason="PyTorch not installed (pip install -e '.[deep]')")
def test_small_network_trains_and_projects_future_cells():
    from reserving_platform.modelling.deep_triangle import deep_triangle
    res, paths, hist = deep_triangle(_fact(), VALUATION, TINY)
    assert set(hist.model) == {0, 1} and hist.val_loss.notna().all()
    ind = res[(res.level == "industry") & (res.value_type == "paid")].set_index("accident_year")
    assert ind.loc[FIRST_AY, "ibnr"] == 0                            # oldest year is already at the horizon
    true_reserve = (ind.premium * ELR - ind.latest).sum()
    assert ind.ibnr.sum() == pytest.approx(true_reserve, rel=0.35)  # small, briefly trained network
    co = paths[(paths.level == "company") & (paths.grcode == 0) & (paths.value_type == "paid")]
    assert (co.development_lag > VALUATION - co.accident_year + 1).all()
    inc = res[(res.level == "industry") & (res.value_type == "incurred")]
    assert (inc.ultimate >= res[(res.level == "industry") & (res.value_type == "paid")].ultimate.values).all()
