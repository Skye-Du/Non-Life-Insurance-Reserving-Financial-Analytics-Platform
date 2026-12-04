"""Ask-the-data guardrails, grounding check, workflow and eval grader (no API calls)."""
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from reserving_platform.assistant import ask as ask_mod
from reserving_platform.assistant.catalog import allowed_tables
from reserving_platform.assistant.evaluate import results_match
from reserving_platform.assistant.sql_guard import UnsafeSQL, check_sql

ALLOWED = allowed_tables()


# --------------------------------------------------------------------------- SQL guard

@pytest.mark.parametrize("sql", [
    "SELECT lob, SUM(ibnr) FROM model_reserve_results GROUP BY lob",
    "WITH t AS (SELECT * FROM dim_company) SELECT COUNT(*) FROM t",
    "SELECT EXTRACT(year FROM DATE '2007-12-31') AS y FROM dim_line_of_business",
    "select 'drop table' as txt from dim_company -- delete",
    "SELECT * FROM close_rollforward;",
])
def test_guard_allows_safe_selects(sql):
    assert check_sql(sql, ALLOWED)


@pytest.mark.parametrize("sql,why", [
    ("DELETE FROM dim_company", "Only SELECT"),
    ("SELECT 1; DROP TABLE dim_company", "one statement"),
    ("WITH x AS (SELECT 1) INSERT INTO dim_company SELECT * FROM x", "INSERT"),
    ("SELECT * FROM read_csv('data/raw/x.csv')", "read_csv"),
    ("SELECT * FROM stg_schedule_p", "not available"),
    ("SELECT * FROM close_commentary", "not available"),
    ("SELECT * FROM information_schema.tables", "not available"),
    ("SELECT getenv('ANTHROPIC_API_KEY')", "getenv"),
    ("", "Empty"),
])
def test_guard_blocks_unsafe(sql, why):
    with pytest.raises(UnsafeSQL, match=why):
        check_sql(sql, ALLOWED)


# --------------------------------------------------------------------------- grounding

def test_grounding_accepts_unit_changes_and_rounding():
    df = pd.DataFrame({"lob": ["medmal"], "reserve": [2424940.0], "ratio": [-0.0645]})
    assert ask_mod.unverified_numbers("It was $2.42bn ($2,424.9m), a ratio of -6.5% in 2007.", df) == []


def test_grounding_flags_invented_numbers():
    df = pd.DataFrame({"reserve": [2424940.0]})
    assert ask_mod.unverified_numbers("Reserves were $3.1bn, up 12%.", df) == ["$3.1bn", "12%"]


# --------------------------------------------------------------------------- workflow

class FakeClient:
    """Returns queued text responses for client.beta.messages.create and records the calls."""

    def __init__(self, texts):
        self.texts, self.calls = list(texts), []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=self.texts.pop(0))],
                               stop_reason="end_turn", _request_id="req_x",
                               usage=SimpleNamespace(input_tokens=10, output_tokens=5))


def plan(sql="", can_answer=True, reason=""):
    return json.dumps({"can_answer": can_answer, "sql": sql, "explanation": "test", "reason": reason})


@pytest.fixture
def offline(monkeypatch):
    monkeypatch.setattr(ask_mod, "catalog", lambda: "CATALOG")
    monkeypatch.setattr(ask_mod, "run_readonly",
                        lambda sql, **kw: (pd.DataFrame({"reserve": [847720.26]}), False))


def test_answered_flow(offline):
    client = FakeClient([plan("SELECT SUM(ibnr) AS reserve FROM model_reserve_results"),
                         "The reserve is $847.7m."])
    res = ask_mod.ask("What is the reserve?", client=client, log=False)
    assert res.status == "answered" and res.unverified_numbers == [] and res.sql_attempts == 1
    assert client.calls[0]["system"][0]["cache_control"] == {"type": "ephemeral"}   # catalog is cached
    assert client.calls[0]["output_config"]["format"]["type"] == "json_schema"


def test_unsafe_sql_gets_one_retry(offline):
    client = FakeClient([plan("DELETE FROM dim_company"),
                         plan("SELECT SUM(ibnr) AS reserve FROM model_reserve_results"),
                         "The reserve is $847.7m."])
    res = ask_mod.ask("What is the reserve?", client=client, log=False)
    assert res.status == "answered" and res.sql_attempts == 2
    assert "Only SELECT" in client.calls[1]["messages"][-1]["content"]


def test_fails_after_two_bad_queries(offline):
    bad = plan("SELECT * FROM stg_schedule_p")
    res = ask_mod.ask("q", client=FakeClient([bad, bad]), log=False)
    assert res.status == "failed" and "not available" in res.error


def test_decline(offline):
    res = ask_mod.ask("Swiss Re 2023?", client=FakeClient([plan(can_answer=False, reason="Not in data")]), log=False)
    assert res.status == "declined" and res.answer == "Not in data"


def test_history_is_passed_for_follow_ups(offline):
    client = FakeClient([plan("SELECT 1 AS reserve FROM dim_company"), "ok"])
    ask_mod.ask("and for incurred?", history=[{"question": "paid reserve?", "sql": "SELECT 2"}],
                client=client, log=False)
    assert "paid reserve?" in client.calls[0]["messages"][0]["content"]


# --------------------------------------------------------------------------- eval grader

def test_results_match_ignores_names_order_and_extra_columns():
    gold = pd.DataFrame({"method": ["cape_cod", "chain_ladder"], "reserve": [3834290.1, 3267680.7]})
    pred = pd.DataFrame({"Method": ["chain_ladder", "cape_cod"], "Paid reserve": [3267680.7, 3834290.1],
                         "share": [0.4, 0.6]})
    assert results_match(gold, pred)


def test_results_match_accepts_percent_scaling_but_not_wrong_values():
    gold = pd.DataFrame({"coverage": [0.5278]})
    assert results_match(gold, pd.DataFrame({"pct": [52.78]}))
    assert not results_match(gold, pd.DataFrame({"pct": [0.60]}))
