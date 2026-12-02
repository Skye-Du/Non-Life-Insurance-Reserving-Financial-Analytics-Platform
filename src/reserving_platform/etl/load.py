"""Load cleaned data into DuckDB (staging layer)."""
import pandas as pd

from reserving_platform.database.connection import get_connection


def load(df: pd.DataFrame, table: str = "stg_schedule_p") -> None:
    with get_connection() as con:
        con.register("tmp_df", df)
        con.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM tmp_df")
        con.unregister("tmp_df")
    print(f"Loaded {table}: {len(df):,} rows")
