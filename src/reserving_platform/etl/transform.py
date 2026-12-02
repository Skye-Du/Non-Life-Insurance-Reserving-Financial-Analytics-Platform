"""Clean the Schedule P data: rename, derive reserving fields, flag data-quality issues."""
import pandas as pd

from reserving_platform.config import get_settings

COLUMN_MAP = {
    "GRCODE": "grcode",
    "GRNAME": "company_name",
    "AccidentYear": "accident_year",
    "DevelopmentYear": "calendar_year",
    "DevelopmentLag": "development_lag",
    "IncurredLosses": "incurred_loss",        # incl. bulk & IBNR, net, with DCC expenses
    "CumPaidLoss": "cum_paid_loss",           # cumulative paid, net, with DCC expenses
    "BulkLoss": "bulk_ibnr",                  # bulk + IBNR reserves
    "EarnedPremDIR": "earned_prem_direct",    # direct & assumed
    "EarnedPremCeded": "earned_prem_ceded",
    "EarnedPremNet": "earned_prem_net",
    "Single": "is_single_entity",
    "PostedReserves2007": "posted_reserves_2007",
}


def transform(raw: pd.DataFrame) -> pd.DataFrame:
    cfg = get_settings()["etl"]
    df = raw.rename(columns=COLUMN_MAP).copy()
    df["lob_name"] = df["lob"].map(cfg["lines_of_business"])
    df["is_single_entity"] = df["is_single_entity"].astype(bool)

    # Derived reserving measures
    df["reported_incurred"] = df["incurred_loss"] - df["bulk_ibnr"]   # case-incurred basis
    df["case_reserve"] = df["reported_incurred"] - df["cum_paid_loss"]
    df = df.sort_values(["lob", "grcode", "accident_year", "development_lag"])
    df["incr_paid_loss"] = (
        df.groupby(["lob", "grcode", "accident_year"])["cum_paid_loss"].diff()
        .fillna(df["cum_paid_loss"])
    )

    # Upper triangle (known at valuation) vs lower triangle (future, for backtesting)
    df["is_observed"] = df["calendar_year"] <= cfg["valuation_year"]

    df = add_quality_flags(df)
    return df.reset_index(drop=True)


def add_quality_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Row-level and company-level data-quality flags. Nothing is dropped here."""
    df["dq_negative_paid"] = df["cum_paid_loss"] < 0
    df["dq_negative_case_reserve"] = df["case_reserve"] < 0

    # Premium is repeated on every development lag, so take one row per accident year
    per_ay = df.drop_duplicates(["lob", "grcode", "accident_year"])
    company = per_ay.groupby(["lob", "grcode"]).agg(
        total_prem=("earned_prem_net", "sum"),
        n_accident_years=("accident_year", "nunique"),
    )
    df = df.join(company, on=["lob", "grcode"])
    df["dq_nonpositive_premium"] = df.pop("total_prem") <= 0
    df["dq_incomplete_triangle"] = df.pop("n_accident_years") < 10
    return df


def validate(df: pd.DataFrame) -> None:
    """Hard checks: fail the pipeline if the data structure is broken."""
    key = ["lob", "grcode", "accident_year", "development_lag"]
    dupes = df.duplicated(key).sum()
    assert dupes == 0, f"{dupes} duplicate rows on {key}"
    assert (df["calendar_year"] == df["accident_year"] + df["development_lag"] - 1).all(), \
        "calendar_year != accident_year + development_lag - 1"
    assert df[list(COLUMN_MAP.values())].notna().all().all(), "unexpected nulls"
