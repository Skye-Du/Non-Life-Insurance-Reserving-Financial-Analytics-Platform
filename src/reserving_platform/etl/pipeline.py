"""Run the full ETL: python -m reserving_platform.etl.pipeline"""
from reserving_platform.database.connection import run_sql_dir
from reserving_platform.etl.extract import extract
from reserving_platform.etl.load import load
from reserving_platform.etl.transform import transform


def run() -> None:
    raw = extract()
    clean = transform(raw)
    load(clean)
    run_sql_dir("marts")  # build star schema / reporting views on top of staging


if __name__ == "__main__":
    run()
