import warnings

import chainladder as cl
import numpy as np
import pandas as pd
import pytest

from reserving_platform.modelling.methods import (
    apriori_elr,
    bornhuetter_ferguson,
    cape_cod,
    chain_ladder,
    development_frame,
    lognormal_quantile,
    mack,
    run_all,
)
from reserving_platform.modelling.triangles import build_triangle, industry_triangle

PATTERN = [0.5, 0.8, 0.95, 1.0]     # cumulative share of ultimate by age
TRUE_ELR = 0.8                      # ultimate / premium in the synthetic data


def _fact(n=4, grcodes=(1, 2)):
    """Companies with an exact development pattern: cumulative = ultimate * PATTERN[age]."""
    rows = []
    for g in grcodes:
        for i, ay in enumerate(range(2004, 2004 + n)):
            ultimate = 1000 * g * (1 + 0.1 * i)
            for lag in range(1, n - i + 1):     # upper triangle only
                rows.append(dict(lob="wkcomp", grcode=g, accident_year=ay, calendar_year=ay + lag - 1,
                                 cum_paid_loss=ultimate * PATTERN[lag - 1],
                                 reported_incurred=ultimate * min(1.0, PATTERN[lag - 1] + 0.1),
                                 earned_prem_net=ultimate / TRUE_ELR))
    return pd.DataFrame(rows)


@pytest.fixture
def tri():
    return build_triangle(_fact())


@pytest.fixture
def dev(tri):
    return development_frame(tri["paid"], tri["premium"])


def _true_ultimate():
    return 1000 * (1 + 0.1 * np.arange(4))


def test_triangle_shape(tri):
    assert tri.shape == (2, 3, 4, 4)
    assert industry_triangle(tri).shape == (1, 3, 4, 4)


def test_development_frame_cdfs(dev):
    company1 = dev[dev.grcode == 1].set_index("accident_year")
    # oldest year is at the last age (CDF 1); youngest is at age 1 (CDF 1/0.5 = 2)
    np.testing.assert_allclose(company1.cdf.values, [1 / p for p in PATTERN[::-1]])


def test_chain_ladder_recovers_known_pattern(dev):
    res = chain_ladder(dev)
    np.testing.assert_allclose(res[res.grcode == 1].ultimate.values, _true_ultimate())
    assert (res.ibnr >= -1e-9).all()


def test_bf_with_true_elr_equals_truth(dev):
    res = bornhuetter_ferguson(dev, TRUE_ELR)
    np.testing.assert_allclose(res[res.grcode == 1].ultimate.values, _true_ultimate())


def test_bf_ibnr_ignores_emerged_losses(dev):
    """BF IBNR depends only on premium, ELR and CDF - not on losses to date."""
    doubled = dev.assign(latest=dev.latest * 2)
    np.testing.assert_allclose(bornhuetter_ferguson(dev, 0.6).ibnr, bornhuetter_ferguson(doubled, 0.6).ibnr)


def test_bf_zero_losses_still_gets_ibnr(dev):
    young = dev.accident_year == dev.accident_year.max()
    res = bornhuetter_ferguson(dev.assign(latest=np.where(young, 0, dev.latest)), 0.7)
    expected = 0.7 * dev.premium[young] * (1 - 1 / dev.cdf[young])
    np.testing.assert_allclose(res.ultimate[young], expected)


def test_cape_cod_estimates_true_elr(dev):
    res = cape_cod(dev)
    np.testing.assert_allclose(res.elr, TRUE_ELR)
    np.testing.assert_allclose(res[res.grcode == 1].ultimate.values, _true_ultimate())


def test_mack_reproduces_mack_1993_raa():
    """Mack (1993) RAA example: total reserve 52,135, total std error ~26,909."""
    raa = cl.load_sample("raa")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res, totals = mack(raa, development_frame(raa, raa))
    assert totals.ibnr.item() == pytest.approx(52135, rel=1e-4)
    assert totals.std_err.item() == pytest.approx(26909, rel=0.005)
    open_years = res[res.ibnr > 0]
    assert (open_years.reserve_p05 < open_years.ibnr).all()
    assert (open_years.ibnr < open_years.reserve_p95).all()
    np.testing.assert_allclose(res.ultimate, chain_ladder(development_frame(raa, raa)).ultimate)


def test_lognormal_quantile():
    mean, sd = 100.0, 30.0
    s2 = np.log(1 + (sd / mean) ** 2)
    assert lognormal_quantile(mean, sd, 0.5) == pytest.approx(np.exp(np.log(mean) - s2 / 2))
    assert lognormal_quantile(mean, 0.0, 0.95) == mean
    assert np.isnan(lognormal_quantile(-5.0, 1.0, 0.95))


def test_apriori_elr_uses_oldest_years_and_overrides():
    df = pd.DataFrame({"lob": ["a"] * 3 + ["b"] * 3, "accident_year": [2001, 2002, 2003] * 2,
                       "ultimate": [80, 90, 500, 60, 60, 60], "premium": [100] * 6})
    elr = apriori_elr(df, mature_years=2, overrides={"b": 0.75})
    assert elr["a"] == pytest.approx(0.85)
    assert elr["b"] == 0.75


def test_run_all_outputs_every_combination(tri):
    res, totals = run_all(tri, industry_triangle(tri), ["paid", "incurred"], mature_years=2)
    assert set(res.method) == {"chain_ladder", "bornhuetter_ferguson", "cape_cod", "mack"}
    assert set(res.level) == {"industry", "company"}
    # (2 companies + 1 industry) x 4 methods x 2 value types x 4 accident years
    assert len(res) == 3 * 4 * 2 * 4
    assert len(totals) == 3 * 2
    assert res.loc[res.level == "industry", "grcode"].isna().all()


def test_project_triangle_fills_lower_triangle_to_ultimate(dev):
    from reserving_platform.modelling.methods import project_triangle
    valuation = int(dev.accident_year.max())
    for res in (chain_ladder(dev), bornhuetter_ferguson(dev, 0.7), cape_cod(dev)):
        one = res[res.grcode == 1]
        proj = project_triangle(one, valuation).pivot(index="accident_year", columns="development_lag",
                                                      values="value")
        assert proj.notna().sum().sum() == 6                     # 4x4 triangle: 3 + 2 + 1 future cells
        np.testing.assert_allclose(proj[4].dropna().values, one.set_index("accident_year").ultimate.iloc[1:])
    # exact pattern -> chain ladder reproduces the true cumulative values
    cl_proj = project_triangle(chain_ladder(dev)[lambda d: d.grcode == 1], valuation)
    youngest = cl_proj[cl_proj.accident_year == valuation].set_index("development_lag").value
    np.testing.assert_allclose(youngest.values, 1300 * np.array(PATTERN[1:]))
