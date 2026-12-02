import chainladder as cl
import numpy as np
import pandas as pd
import pytest

from reserving_platform.modelling.methods import chain_ladder, run_all
from reserving_platform.modelling.triangles import build_triangle, industry_triangle


def _fact(n=4, grcodes=(1, 2)):
    """Two companies with a known development pattern: cumulative = base * [0.5, 0.8, 0.95, 1.0]."""
    pattern = [0.5, 0.8, 0.95, 1.0]
    rows = []
    for g in grcodes:
        for i, ay in enumerate(range(2004, 2004 + n)):
            base = 1000 * g * (1 + 0.1 * i)
            for lag in range(1, n - i + 1):     # upper triangle only
                rows.append(dict(lob="wkcomp", grcode=g, accident_year=ay, calendar_year=ay + lag - 1,
                                 cum_paid_loss=base * pattern[lag - 1],
                                 reported_incurred=base * min(1.0, pattern[lag - 1] + 0.1),
                                 earned_prem_net=base * 1.25))
    return pd.DataFrame(rows)


def test_triangle_shape():
    tri = build_triangle(_fact())
    assert tri.shape == (2, 3, 4, 4)
    assert industry_triangle(tri).shape == (1, 3, 4, 4)


def test_chain_ladder_recovers_known_pattern():
    tri = build_triangle(_fact())
    res = chain_ladder(tri["paid"])
    company1 = res[res.grcode == 1].set_index("accident_year")
    expected = 1000 * (1 + 0.1 * np.arange(4))
    np.testing.assert_allclose(company1.ultimate.values, expected, rtol=1e-9)
    assert (res.ibnr >= -1e-9).all()


def test_run_all_outputs_every_combination():
    res = run_all(build_triangle(_fact()), ["paid", "incurred"])
    assert set(res.method) == {"chain_ladder", "cape_cod"}
    assert set(res.value_type) == {"paid", "incurred"}
    assert len(res) == 2 * 2 * 2 * 4    # companies x methods x values x accident years
