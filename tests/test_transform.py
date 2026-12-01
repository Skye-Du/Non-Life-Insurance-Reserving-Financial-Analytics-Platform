import pandas as pd

from reserving_platform.etl.transform import standardise_columns, transform_claims


def test_standardise_columns():
    df = pd.DataFrame(columns=["Claim ID", " Paid Amount "])
    assert list(standardise_columns(df).columns) == ["claim_id", "paid_amount"]


def test_development_year():
    df = pd.DataFrame({"Accident Date": ["2020-03-01"], "Payment Date": ["2022-01-15"], "Paid Amount": [100]})
    out = transform_claims(df)
    assert out.loc[0, "accident_year"] == 2020
    assert out.loc[0, "development_year"] == 3
