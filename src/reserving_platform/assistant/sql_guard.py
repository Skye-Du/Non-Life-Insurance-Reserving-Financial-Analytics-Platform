"""Safety checks and sandboxed execution for model-written SQL.

Defence in depth:
1. Static checks: one statement, SELECT/WITH only, no write/admin keywords or file/network functions,
   and only tables from the catalog allowlist (or CTEs defined in the query).
2. Sandboxed connection: DuckDB read_only=True with enable_external_access=false (no file reads,
   ATTACH, COPY, INSTALL, or settings changes), a row limit and a time limit.
"""
import re
import threading

import duckdb
import pandas as pd

from reserving_platform.config import path

FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|truncate|attach|detach|copy|export|import|install|"
    r"load|pragma|set|reset|call|checkpoint|vacuum|grant|revoke|begin|commit|rollback|use)\b", re.I)
FILE_FUNCS = re.compile(r"\b(read_\w+|glob|parquet_\w+|sniff_csv|getenv|current_setting)\s*\(", re.I)
TABLE_REF = re.compile(r"\b(?:from|join)\s+([A-Za-z_][\w.]*)", re.I)
SQL_FROM_FUNCS = re.compile(r"\b(extract|substring|trim|overlay|position)\s*\([^()]*\)", re.I)
CTE_NAME = re.compile(r"(?:\bwith\b|,)\s*(?:recursive\s+)?([A-Za-z_]\w*)\s+as\s*\(", re.I)


class UnsafeSQL(ValueError):
    pass


def _strip(sql: str) -> str:
    """Remove comments and string literals so checks only see SQL keywords and identifiers."""
    sql = re.sub(r"--[^\n]*", " ", sql)
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.S)
    return re.sub(r"'(?:[^']|'')*'", "''", sql)


def check_sql(sql: str, allowed: set[str]) -> str:
    """Return the cleaned single statement, or raise UnsafeSQL explaining why it was rejected."""
    if not sql or not sql.strip():
        raise UnsafeSQL("Empty query.")
    body = sql.strip().rstrip(";").strip()
    bare = _strip(body)
    if ";" in bare:
        raise UnsafeSQL("Only one statement is allowed.")
    if not re.match(r"^\s*(select|with)\b", bare, re.I):
        raise UnsafeSQL("Only SELECT queries are allowed.")
    if m := FORBIDDEN.search(bare):
        raise UnsafeSQL(f"Keyword not allowed: {m.group(1).upper()}")
    if m := FILE_FUNCS.search(bare):
        raise UnsafeSQL(f"Function not allowed: {m.group(1)}")
    ctes = {n.lower() for n in CTE_NAME.findall(bare)}
    # EXTRACT(year FROM x), SUBSTRING(x FROM n), TRIM(... FROM x) use FROM without naming a table
    no_funcs = SQL_FROM_FUNCS.sub("f()", bare)
    for ref in TABLE_REF.findall(no_funcs):
        name = ref.lower()
        if name not in ctes and name not in allowed:
            raise UnsafeSQL(f"Table not available to the assistant: {ref}")
    return body


def run_readonly(sql: str, max_rows: int = 200, timeout_s: float = 15.0) -> tuple[pd.DataFrame, bool]:
    """Execute on a sandboxed read-only connection. Returns (rows, truncated)."""
    con = duckdb.connect(str(path("database")), read_only=True, config={"enable_external_access": "false"})
    timer = threading.Timer(timeout_s, con.interrupt)
    try:
        timer.start()
        df = con.execute(f"SELECT * FROM ({sql}) AS q LIMIT {max_rows + 1}").df()
    except duckdb.InterruptException as e:
        raise TimeoutError(f"Query exceeded {timeout_s:.0f}s and was stopped.") from e
    finally:
        timer.cancel()
        con.close()
    return df.head(max_rows), len(df) > max_rows
