"""Ask the data: a fixed three-step workflow (not a free-running agent).

1. Claude writes ONE read-only SQL query for the question (structured output), or declines when the
   data cannot answer it.
2. The code checks the query (sql_guard.check_sql) and runs it in a sandboxed read-only connection.
   If it is rejected or fails, Claude gets one retry with the error message.
3. Claude writes a short answer from the result rows only. Every number in the answer is then checked
   against the result values (grounding check) and any unverified figure is flagged to the user.

Each question is logged to reports/output/assistant_log.jsonl.
"""
import json
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from reserving_platform.assistant.catalog import allowed_tables, build_catalog
from reserving_platform.assistant.sql_guard import check_sql, run_readonly
from reserving_platform.config import get_settings, path

SQL_SYSTEM = """You translate questions about an insurance reserving database into ONE DuckDB SQL query.

Rules
- Use only the tables and columns in the catalog below. Write a single SELECT (CTEs allowed).
- Return the rows needed to answer: a single figure, or a small table (at most about 50 rows), with
  readable column aliases. Join dim_line_of_business for line names and dim_company for company names.
- Respect the notes: amounts are USD thousands; filter level ('industry' vs 'company'); use
  valuation_year = 2007 for current model results unless the question asks otherwise.
- Do not round in SQL unless asked; the answer step formats numbers.
- If the question cannot be answered from this data (for example it needs data that is not in the
  catalog, is outside 1998-2016, or is not about this data), set can_answer to false, leave sql empty
  and explain why in reason.
- If the question is ambiguous, choose the most standard reserving interpretation and state the
  assumption in explanation.

"""

ANSWER_SYSTEM = """You answer a question about insurance reserving data using ONLY the query result given.

Rules
- Two to five sentences, plain language for finance colleagues. Lead with the direct answer.
- Use only numbers that appear in the result (you may change units and round). Amounts in the result
  are USD thousands: write 2424940 as $2.42bn and 412300 as $412.3m. Show ratios stored as decimals
  as percentages (0.064 -> 6.4%).
- Do not calculate new figures (no sums, differences or ratios that are not in the result).
- If the result is empty or does not answer the question, say so.
- Mention any assumption from the query explanation that affects the answer."""


def _sql_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "can_answer": {"type": "boolean"},
            "sql": {"type": "string"},
            "explanation": {"type": "string"},
            "reason": {"type": "string"},
        },
        "required": ["can_answer", "sql", "explanation", "reason"],
        "additionalProperties": False,
    }


@dataclass
class AskResult:
    question: str
    status: str = "pending"          # answered | declined | failed
    sql: str = ""
    explanation: str = ""
    reason: str = ""
    answer: str = ""
    columns: list = field(default_factory=list)
    rows: list = field(default_factory=list)
    truncated: bool = False
    unverified_numbers: list = field(default_factory=list)
    error: str = ""
    sql_attempts: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    request_ids: list = field(default_factory=list)
    question_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows, columns=self.columns)


class AssistantError(RuntimeError):
    pass


# --------------------------------------------------------------------------- Claude calls

_catalog_cache: str | None = None


def catalog() -> str:
    global _catalog_cache
    if _catalog_cache is None:
        _catalog_cache = build_catalog()
    return _catalog_cache


def _call(client, system: list | str, messages: list, effort: str, schema: dict | None, res: AskResult):
    import anthropic

    output_config = {"effort": effort}
    if schema:
        output_config["format"] = {"type": "json_schema", "schema": schema}
    try:
        response = client.beta.messages.create(
            model=get_settings()["ai"]["model"],
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            thinking={"type": "adaptive"},
            output_config=output_config,
            system=system,
            messages=messages,
        )
    except anthropic.AuthenticationError as e:
        raise AssistantError("No valid Anthropic credentials: set ANTHROPIC_API_KEY and retry.") from e
    except anthropic.RateLimitError as e:
        raise AssistantError("Rate limited by the Anthropic API; try again shortly.") from e
    except anthropic.APIStatusError as e:
        raise AssistantError(f"Anthropic API error {e.status_code}: {e.message}") from e
    except anthropic.APIConnectionError as e:
        raise AssistantError("Could not reach the Anthropic API (network error).") from e

    res.input_tokens += getattr(response.usage, "input_tokens", 0) or 0
    res.output_tokens += getattr(response.usage, "output_tokens", 0) or 0
    res.request_ids.append(getattr(response, "_request_id", None))
    if response.stop_reason == "refusal":
        raise AssistantError("The model declined this question.")
    if response.stop_reason == "max_tokens":
        raise AssistantError("The response was cut off (max_tokens reached).")
    text = next((b.text for b in response.content if b.type == "text"), "")
    return response, text


def _history_text(history: list[dict] | None) -> str:
    """Last few questions and their SQL, so follow-ups like 'and for incurred?' work."""
    if not history:
        return ""
    turns = [f"Q: {h['question']}\nSQL: {h.get('sql') or '(none)'}" for h in history[-3:]]
    return "Earlier questions in this conversation (for context):\n" + "\n\n".join(turns) + "\n\n"


def ask(question: str, history: list[dict] | None = None, client=None, log: bool = True) -> AskResult:
    cfg = get_settings()["ai"]
    res = AskResult(question=question.strip())
    if client is None:
        import anthropic
        client = anthropic.Anthropic()

    # Stable system prompt + catalog first, so it can be prompt-cached across questions
    system = [{"type": "text", "text": SQL_SYSTEM + catalog(), "cache_control": {"type": "ephemeral"}}]
    messages = [{"role": "user", "content": _history_text(history) + f"Question: {res.question}"}]
    try:
        df = None
        for res.sql_attempts in (1, 2):
            response, text = _call(client, system, messages, cfg.get("sql_effort", "high"), _sql_schema(), res)
            plan = json.loads(text)
            res.sql, res.explanation, res.reason = plan["sql"].strip(), plan["explanation"], plan["reason"]
            if not plan["can_answer"]:
                res.status = "declined"
                res.answer = res.reason or "This question cannot be answered from the available data."
                return _finish(res, log)
            try:
                df, res.truncated = run_readonly(check_sql(res.sql, allowed_tables()))
                break
            except Exception as err:   # rejected by the guard, timed out or a DuckDB error: report it back
                res.error = f"{type(err).__name__}: {err}"
                messages += [{"role": "assistant", "content": response.content},
                             {"role": "user", "content": f"The query failed: {res.error}\nReturn a corrected query."}]
        if df is None:
            res.status = "failed"
            return _finish(res, log)
        res.error = ""
        res.columns = [str(c) for c in df.columns]
        res.rows = json.loads(df.to_json(orient="values", date_format="iso"))

        result_text = df.to_csv(index=False) if len(df) else "(no rows)"
        _, res.answer = _call(
            client, ANSWER_SYSTEM,
            [{"role": "user", "content": f"Question: {res.question}\n\nQuery explanation: {res.explanation}\n\n"
                                         f"Result ({len(df)} rows{', truncated' if res.truncated else ''}):\n"
                                         f"{result_text}"}],
            cfg.get("answer_effort", "medium"), None, res)
        res.unverified_numbers = unverified_numbers(res.answer, df, res.question)
        res.status = "answered"
    except AssistantError as err:
        res.status, res.error = "failed", str(err)
    return _finish(res, log)


# --------------------------------------------------------------------------- grounding check

NUMBER = re.compile(r"(?<![\w.])[-+]?\$?\d[\d,]*(?:\.\d+)?\s*(?:%|bn|billion|m\b|million|k\b|thousand)?", re.I)


def _candidates(df: pd.DataFrame) -> np.ndarray:
    vals = df.select_dtypes("number").to_numpy(dtype=float).ravel()
    vals = vals[np.isfinite(vals)]
    # A figure may be shown in thousands, millions, billions, or as a percentage of a decimal ratio
    return np.concatenate([vals, vals / 1e3, vals / 1e6, vals * 100, [len(df)]])


def unverified_numbers(answer: str, df: pd.DataFrame, question: str = "") -> list[str]:
    """Numbers in the answer that cannot be matched to a value in the result (after unit changes)."""
    cands = _candidates(df)
    flagged = []
    for raw in NUMBER.findall(answer):
        token = raw.strip()
        digits = re.sub(r"[^\d.]", "", token)
        if not digits or digits == ".":
            continue
        value = float(digits)
        if token.startswith("-"):
            value = -value
        # Years and small counts mentioned in the question are not figures to verify
        if re.fullmatch(r"(19|20)\d{2}", digits) or (digits in question and value <= 100):
            continue
        decimals = len(digits.split(".")[1]) if "." in digits else 0
        tol = 0.5 * 10 ** -decimals + 1e-9
        if not np.any(np.abs(np.abs(cands) - abs(value)) <= tol):
            flagged.append(token)
    return flagged


# --------------------------------------------------------------------------- logging

def _finish(res: AskResult, log: bool) -> AskResult:
    if log:
        entry = asdict(res)
        entry.pop("rows")
        entry["n_rows"] = len(res.rows)
        entry["asked_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        _append(entry)
    return res


def record_feedback(question_id: str, helpful: bool, comment: str = "") -> None:
    _append({"question_id": question_id, "feedback": "helpful" if helpful else "not_helpful",
             "comment": comment, "at": datetime.now(timezone.utc).isoformat(timespec="seconds")})


def _append(entry: dict) -> None:
    log = path("reports") / "assistant_log.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as f:
        f.write(json.dumps(entry, default=str) + "\n")
