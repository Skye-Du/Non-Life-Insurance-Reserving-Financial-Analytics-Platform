"""Clean and standardise raw data: types, column names, derived fields, quality checks."""
import pandas as pd


def standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = df.columns.str.strip().str.lower().str.replace(r"[^a-z0-9]+", "_", regex=True)
    return df


def transform_claims(df: pd.DataFrame) -> pd.DataFrame:
    df = standardise_columns(df)
    # TODO: adapt to the real dataset's columns
    # Typical fields: claim_id, policy_id, line_of_business, accident_date,
    # report_date, payment_date, paid_amount, incurred_amount, case_reserve
    for col in ("accident_date", "report_date", "payment_date"):
        if col in df:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    if "accident_date" in df:
        df["accident_year"] = df["accident_date"].dt.year
    if {"accident_date", "payment_date"} <= set(df.columns):
        # Development period in years (1 = first year)
        df["development_year"] = df["payment_date"].dt.year - df["accident_date"].dt.year + 1
    return df.drop_duplicates()


def transform_policies(df: pd.DataFrame) -> pd.DataFrame:
    df = standardise_columns(df)
    for col in ("inception_date", "expiry_date"):
        if col in df:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df.drop_duplicates()


def transform(raw: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    return {
        "claims": transform_claims(raw["claims"]),
        "policies": transform_policies(raw["policies"]),
    }
