import pandas as pd
import pytest

from reserving_platform.etl.extract import lob_from_filename
from reserving_platform.etl.transform import transform, validate


def _raw(grcode=1, years=(2006, 2007), prem=100.0):
    """Tiny Schedule P extract: one company, given accident years, lags 1-2."""
    rows = []
    for ay in years:
        for lag, (inc, paid, bulk) in enumerate([(80, 30, 20), (90, 60, 5)], start=1):
            rows.append(dict(GRCODE=grcode, GRNAME="Test Co", AccidentYear=ay, DevelopmentYear=ay + lag - 1,
                             DevelopmentLag=lag, IncurredLosses=inc, CumPaidLoss=paid, BulkLoss=bulk,
                             EarnedPremDIR=prem, EarnedPremCeded=0, EarnedPremNet=prem, Single=1,
                             PostedReserves2007=50.0))
    return pd.DataFrame(rows).assign(lob="wkcomp", source_file="test.csv")


@pytest.mark.parametrize("name,lob", [
    ("comauto_pos_98-07.csv", "comauto"),
    ("ppauto_pos98-07 (1).csv", "ppauto"),
    ("wkcomp_pos_98-07.csv", "wkcomp"),
])
def test_lob_from_filename(name, lob):
    assert lob_from_filename(name) == lob


def test_derived_fields():
    df = transform(_raw())
    first = df[(df.accident_year == 2006) & (df.development_lag == 1)].iloc[0]
    second = df[(df.accident_year == 2006) & (df.development_lag == 2)].iloc[0]
    assert first.reported_incurred == 60          # 80 incurred - 20 bulk/IBNR
    assert first.case_reserve == 30               # 60 reported - 30 paid
    assert first.incr_paid_loss == 30
    assert second.incr_paid_loss == 30            # 60 - 30
    assert first.lob_name == "Workers' Compensation"


def test_observed_flag_splits_at_valuation_year():
    df = transform(_raw(years=(2007,)))
    assert df.set_index("development_lag").is_observed.to_dict() == {1: True, 2: False}


def test_quality_flags():
    df = transform(_raw(prem=0, years=(2007,)))
    assert df.dq_nonpositive_premium.all()
    assert df.dq_incomplete_triangle.all()        # only 1 of 10 accident years


def test_validate_rejects_duplicates():
    raw = _raw()
    with pytest.raises(AssertionError, match="duplicate"):
        validate(transform(pd.concat([raw, raw.iloc[[0]]])))
