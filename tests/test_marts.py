"""Run the SQL marts against a tiny in-memory database and check the financial logic."""
import duckdb
import pandas as pd
import pytest

from reserving_platform.config import PROJECT_ROOT
from reserving_platform.etl.transform import transform


def _raw():
    """One company, accident years 2006-2007, observed to 2007 plus one later diagonal.

    AY2006 incurred: 100 at lag 1 (2006), 110 at lag 2 (2007) -> +10 adverse in calendar year 2007.
    """
    rows = [
        # AccidentYear, DevelopmentYear, Lag, Incurred, Paid, Bulk
        (2006, 2006, 1, 100, 40, 20),
        (2006, 2007, 2, 110, 70, 10),
        (2007, 2007, 1, 120, 50, 30),
        (2007, 2008, 2, 115, 80, 5),
    ]
    return pd.DataFrame([dict(GRCODE=1, GRNAME="Test", AccidentYear=ay, DevelopmentYear=cy, DevelopmentLag=lag,
                              IncurredLosses=inc, CumPaidLoss=paid, BulkLoss=bulk, EarnedPremDIR=200,
                              EarnedPremCeded=50, EarnedPremNet=150, Single=1, PostedReserves2007=0)
                         for ay, cy, lag, inc, paid, bulk in rows]).assign(lob="wkcomp", source_file="t.csv")


@pytest.fixture
def con():
    con = duckdb.connect()
    con.register("df", transform(_raw()))
    con.execute("CREATE TABLE stg_schedule_p AS SELECT * FROM df")
    for f in sorted((PROJECT_ROOT / "sql" / "marts").glob("*.sql")):
        con.execute(f.read_text())
    return con


def test_reinsurance_cession_rate(con):
    r = con.execute("SELECT cession_rate, retention_rate, dq_premium_not_additive FROM mart_reinsurance").df()
    assert (r.cession_rate == 0.25).all() and (r.retention_rate == 0.75).all()
    assert not r.dq_premium_not_additive.any()


def test_calendar_year_prior_year_development(con):
    cy = con.execute("SELECT * FROM mart_calendar_year ORDER BY calendar_year").df().set_index("calendar_year")
    assert list(cy.index) == [2006, 2007]                       # 2008 is not observed at valuation
    assert cy.loc[2006, "prior_year_development"] == 0
    assert cy.loc[2007, "prior_year_development"] == 10         # AY2006: 100 -> 110
    assert cy.loc[2007, "current_ay_incurred"] == 120
    assert cy.loc[2007, "incurred_in_year"] == 130
    assert cy.loc[2007, "paid_in_year"] == 30 + 50              # AY2006 70-40, AY2007 50
    assert cy.loc[2007, "booked_reserve_end"] == (110 - 70) + (120 - 50)

