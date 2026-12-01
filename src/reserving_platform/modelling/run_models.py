"""Run reserving models and write results back to the database.

python -m reserving_platform.modelling.run_models
"""
import pandas as pd

from reserving_platform.database.connection import get_connection
from reserving_platform.modelling.methods import chain_ladder, mack
from reserving_platform.modelling.triangles import build_triangle, load_triangle_data


def run() -> None:
    tri = build_triangle(load_triangle_data())
    results = pd.concat([chain_ladder(tri), mack(tri)], ignore_index=True)
    with get_connection() as con:
        con.register("res", results)
        con.execute("CREATE OR REPLACE TABLE model_reserve_results AS SELECT * FROM res")
    print(results.groupby("method")[["latest", "ultimate", "ibnr"]].sum())


if __name__ == "__main__":
    run()
