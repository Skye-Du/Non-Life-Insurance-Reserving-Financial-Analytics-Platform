"""Load cleaned data into the DuckDB analytical database (staging layer)."""
import pandas as pd

from reserving_platform.database.connection import get_connection


def load(tables: dict[str, pd.DataFrame]) -> None:
    with get_connection() as con:
        for name, df in tables.items():
            con.register("tmp_df", df)
            con.execute(f"CREATE OR REPLACE TABLE stg_{name} AS SELECT * FROM tmp_df")
            con.unregister("tmp_df")
            print(f"Loaded stg_{name}: {len(df):,} rows")
