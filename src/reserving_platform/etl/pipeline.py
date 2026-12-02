"""Run the full ETL: python -m reserving_platform.etl.pipeline"""
from reserving_platform.database.connection import run_sql_dir
from reserving_platform.etl.extract import extract
from reserving_platform.etl.load import load
from reserving_platform.etl.transform import transform, validate


def run() -> None:
    df = transform(extract())
    validate(df)
    load(df)
    run_sql_dir("marts")  # dimensions, facts and reporting marts on top of staging


if __name__ == "__main__":
    run()
