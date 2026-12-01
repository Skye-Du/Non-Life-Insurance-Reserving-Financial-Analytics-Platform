"""DuckDB connection helpers."""
from contextlib import contextmanager

import duckdb

from reserving_platform.config import PROJECT_ROOT, path


@contextmanager
def get_connection(read_only: bool = False):
    db = path("database")
    db.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db), read_only=read_only)
    try:
        yield con
    finally:
        con.close()


def run_sql_dir(subdir: str) -> None:
    """Execute every .sql file in sql/<subdir> in filename order."""
    with get_connection() as con:
        for f in sorted((PROJECT_ROOT / "sql" / subdir).glob("*.sql")):
            con.execute(f.read_text())
            print(f"Ran {f.name}")


def query(sql: str):
    with get_connection(read_only=True) as con:
        return con.execute(sql).df()
