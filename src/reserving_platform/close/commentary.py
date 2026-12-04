"""AI-drafted close commentary with guardrails.

Guardrails
1. Numbers by construction: Claude receives the close-pack facts as keys (e.g. "medmal.pyd_pct_opening")
   and must cite every figure as {{key}}. The renderer substitutes the formatted value from the facts.
   Any digit written directly (other than a four-digit year) or any unknown key fails validation;
   Claude gets one retry with the errors listed, otherwise the draft is stored as failed_validation.
2. Human in the loop: every commentary is stored as "draft" and only becomes "approved" when a named
   reviewer signs it off (dashboard Close Pack page or approve_commentary()).
3. Audit trail: each call is appended to reports/output/ai_audit_log.jsonl (model, request id,
   token usage, prompt and facts hashes, validation result).
"""
import hashlib
import json
import re
import uuid
from datetime import datetime, timezone

import pandas as pd

from reserving_platform.config import get_settings, path
from reserving_platform.database.connection import get_connection, query

PLACEHOLDER = re.compile(r"\{\{\s*([A-Za-z0-9_.]+)\s*\}\}")
YEAR = re.compile(r"\b(19|20)\d{2}\b")

SYSTEM_PROMPT = """You are a reserving actuary drafting the year-end reserve close commentary for a \
non-life insurer's finance leadership. You write clear, neutral, decision-oriented prose.

How to use the facts
- You receive a JSON object of facts. Each fact has a key, a formatted value and a description.
- Every number in your text must be written as a placeholder {{key}} using a key from the facts, \
for example "prior-year development was {{medmal.pyd_pct_opening}} of opening reserves". The \
placeholder is replaced by the exact value afterwards.
- Never write a digit yourself. The only exception is a four-digit year such as 2007. Write "two \
lines" or "several companies", not "2 lines". Do not round, add or derive new numbers.
- Only state what the facts support. When you suggest a reason for a movement, label it as a \
possible driver to investigate, not a conclusion.

Definitions
- Booked reserve = the companies' own incurred (case + bulk/IBNR) minus paid, as filed.
- Prior-year development (PYD) = change in booked incurred during the year on earlier accident \
years. Positive = adverse (strengthening), negative = favourable (release).
- Actual vs expected (AvE) compares development in the close year with what the prior year-end \
chain ladder expected. A/E above one means more development than expected.
- Model reserves (chain ladder, Bornhuetter-Ferguson, Cape Cod) are paid-basis projections to \
development lag ten with no tail factor, so they understate long-tailed lines; treat a booked \
reserve above them with that caveat in mind.

Output
- headline: one sentence, at most 25 words.
- overview: three to five sentences on the total portfolio.
- lines: one entry per line of business in the facts, two to four sentences each.
- exceptions: three to five sentences summarising the most important exceptions.
- questions_for_review: two to four specific questions the reserving committee should ask."""


def _schema(lobs: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "headline": {"type": "string"},
            "overview": {"type": "string"},
            "lines": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"lob": {"type": "string", "enum": lobs}, "commentary": {"type": "string"}},
                    "required": ["lob", "commentary"],
                    "additionalProperties": False,
                },
            },
            "exceptions": {"type": "string"},
            "questions_for_review": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["headline", "overview", "lines", "exceptions", "questions_for_review"],
        "additionalProperties": False,
    }


# --------------------------------------------------------------------------- facts

def money(k: float) -> str:
    """USD thousands -> $2.42bn / $412.3m / $950k."""
    if k is None or pd.isna(k):
        return "n/a"
    sign, a = ("-" if k < 0 else ""), abs(k)
    if a >= 1e6:
        return f"{sign}${a / 1e6:,.2f}bn"
    if a >= 1e3:
        return f"{sign}${a / 1e3:,.1f}m"
    return f"{sign}${a:,.0f}k"


def pct(x: float, signed: bool = False) -> str:
    return "n/a" if x is None or pd.isna(x) else (f"{x:+.1%}" if signed else f"{x:.1%}")


def ratio(x: float) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x:.2f}"


def build_facts(pack: dict[str, pd.DataFrame], max_exceptions: int) -> dict[str, dict]:
    """Flatten the close pack into {key: {"value": formatted, "description": ...}}."""
    facts: dict[str, dict] = {}

    def put(key, value, description):
        facts[key] = {"value": value, "description": description}

    roll = pack["close_rollforward"].query("level == 'industry'").set_index("lob")
    ave = pack["close_ave"].query("level == 'industry'").set_index(["lob", "value_type"])
    mvb = pack["close_model_vs_booked"].query("level == 'industry'").set_index("lob")
    ex = pack["close_exceptions"]
    names = query("SELECT lob, lob_name FROM dim_line_of_business").set_index("lob").lob_name
    companies = query("SELECT lob, grcode, company_name FROM dim_company")

    y = int(pack["close_rollforward"].close_year.iloc[0])
    put("close.year", str(y), "Close year-end")
    put("close.prior_year", str(y - 1), "Prior year-end")
    tot = roll[["opening_reserve", "paid_on_prior_years", "prior_year_development", "new_ay_reserve",
                "closing_reserve"]].sum()
    put("total.opening_reserve", money(tot.opening_reserve), "Booked reserve at prior year-end, all lines")
    put("total.closing_reserve", money(tot.closing_reserve), "Booked reserve at close, all lines")
    put("total.paid_on_prior_years", money(tot.paid_on_prior_years), "Paid in the year on prior accident years")
    put("total.prior_year_development", money(tot.prior_year_development),
        "Prior-year development, all lines (negative = favourable)")
    put("total.pyd_pct_opening", pct(tot.prior_year_development / tot.opening_reserve, True),
        "Prior-year development as share of opening reserve")
    put("total.new_ay_reserve", money(tot.new_ay_reserve), "Reserve booked on the new accident year")
    put("total.reserve_change_pct", pct(tot.closing_reserve / tot.opening_reserve - 1, True),
        "Change in booked reserve over the year")
    put("total.n_exceptions", str(len(ex)), "Number of exceptions raised")
    put("total.n_high", str(int((ex.severity == "high").sum())), "Number of high-severity exceptions")

    for lob, r in roll.iterrows():
        n = names[lob]
        put(f"{lob}.name", n, "Line of business name")
        put(f"{lob}.opening_reserve", money(r.opening_reserve), f"{n}: opening booked reserve")
        put(f"{lob}.closing_reserve", money(r.closing_reserve), f"{n}: closing booked reserve")
        put(f"{lob}.paid_on_prior_years", money(r.paid_on_prior_years), f"{n}: paid on prior accident years")
        put(f"{lob}.prior_year_development", money(r.prior_year_development),
            f"{n}: prior-year development (negative = favourable)")
        put(f"{lob}.pyd_pct_opening", pct(r.pyd_pct_opening, True), f"{n}: PYD as share of opening reserve")
        put(f"{lob}.new_ay_reserve", money(r.new_ay_reserve), f"{n}: reserve on the new accident year")
        put(f"{lob}.new_ay_loss_ratio", pct(r.new_ay_loss_ratio), f"{n}: new accident year booked loss ratio")
        put(f"{lob}.reserve_change_pct", pct(r.reserve_change_pct, True), f"{n}: change in booked reserve")
        for vt in ("paid", "incurred"):
            if (lob, vt) in ave.index:
                a = ave.loc[(lob, vt)]
                put(f"{lob}.ave_{vt}_expected", money(a.expected_in_year), f"{n}: expected {vt} development in year")
                put(f"{lob}.ave_{vt}_actual", money(a.actual_in_year), f"{n}: actual {vt} development in year")
                put(f"{lob}.ave_{vt}_ratio", ratio(a.ae_ratio), f"{n}: actual / expected {vt} development")
        if lob in mvb.index:
            m = mvb.loc[lob]
            for col, label in (("cl_reserve", "chain ladder"), ("bf_reserve", "Bornhuetter-Ferguson"),
                               ("cc_reserve", "Cape Cod")):
                put(f"{lob}.{col}", money(m[col]), f"{n}: {label} paid reserve at close (no tail)")
            put(f"{lob}.booked_vs_cl_pct", pct(m.booked_vs_cl_pct, True), f"{n}: booked reserve vs chain ladder")
        put(f"{lob}.n_company_exceptions", str(int(((ex.lob == lob) & (ex.level == "company")).sum())),
            f"{n}: company-level exceptions")

    for i, e in enumerate(ex.head(max_exceptions).itertuples(), start=1):
        who = "all companies" if pd.isna(e.grcode) else companies.query(
            "lob == @e.lob and grcode == @e.grcode").company_name.squeeze()
        put(f"exc{i}.id", e.exception_id, "Exception id")
        put(f"exc{i}.severity", e.severity, "Exception severity")
        put(f"exc{i}.line", names[e.lob], "Exception line of business")
        put(f"exc{i}.company", str(who), "Company (or all companies for industry level)")
        put(f"exc{i}.rule", e.rule, "Exception rule")
        put(f"exc{i}.detail", e.message, "Exception detail")
    return facts


# --------------------------------------------------------------------------- validation & rendering

def validate(draft: dict, facts: dict) -> list[str]:
    """Return a list of problems: unknown placeholders or digits written outside placeholders."""
    errors = []
    for field, text in _texts(draft):
        for key in PLACEHOLDER.findall(text):
            if key not in facts:
                errors.append(f"{field}: unknown fact key {{{{{key}}}}}")
        bare = YEAR.sub("", PLACEHOLDER.sub("", text))
        digits = re.findall(r"[^\s]*\d[^\s]*", bare)
        if digits:
            errors.append(f"{field}: number(s) written without a placeholder: {', '.join(digits[:5])}")
    return errors


def render(draft: dict, facts: dict) -> dict:
    """Replace every {{key}} with its formatted value."""
    sub = lambda t: PLACEHOLDER.sub(lambda m: facts.get(m.group(1), {}).get("value", m.group(0)), t)  # noqa: E731
    return {
        "headline": sub(draft["headline"]),
        "overview": sub(draft["overview"]),
        "lines": [{"lob": ln["lob"], "commentary": sub(ln["commentary"])} for ln in draft["lines"]],
        "exceptions": sub(draft["exceptions"]),
        "questions_for_review": [sub(q) for q in draft["questions_for_review"]],
    }


def _texts(draft: dict):
    yield "headline", draft.get("headline", "")
    yield "overview", draft.get("overview", "")
    for ln in draft.get("lines", []):
        yield f"lines[{ln.get('lob')}]", ln.get("commentary", "")
    yield "exceptions", draft.get("exceptions", "")
    for i, q in enumerate(draft.get("questions_for_review", [])):
        yield f"questions_for_review[{i}]", q


# --------------------------------------------------------------------------- Claude call

class CommentaryError(RuntimeError):
    pass


def _call(client, model: str, effort: str, schema: dict, messages: list):
    import anthropic

    try:
        response = client.beta.messages.create(
            model=model,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",                       # re-run on a fallback model if a request is declined
            thinking={"type": "adaptive"},
            output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
            system=SYSTEM_PROMPT,
            messages=messages,
        )
    except anthropic.AuthenticationError as e:
        raise CommentaryError("No valid Anthropic credentials: set ANTHROPIC_API_KEY "
                              "(or run `ant auth login`) and retry.") from e
    except anthropic.RateLimitError as e:
        raise CommentaryError("Rate limited by the Anthropic API; retry shortly.") from e
    except anthropic.APIStatusError as e:
        raise CommentaryError(f"Anthropic API error {e.status_code}: {e.message}") from e
    except anthropic.APIConnectionError as e:
        raise CommentaryError("Could not reach the Anthropic API (network error).") from e

    if response.stop_reason == "refusal":
        raise CommentaryError("The model declined to write the commentary.")
    if response.stop_reason == "max_tokens":
        raise CommentaryError("The commentary was cut off (max_tokens reached).")
    text = next((b.text for b in response.content if b.type == "text"), None)
    if text is None:
        raise CommentaryError("The response contained no text block.")
    return response, json.loads(text)


def generate_commentary(pack: dict[str, pd.DataFrame], client=None, dry_run: bool = False) -> dict:
    """Draft, validate (with one corrective retry), render and store the close commentary."""
    cfg = get_settings()["ai"]
    y = int(pack["close_rollforward"].close_year.iloc[0])
    facts = build_facts(pack, cfg["max_exceptions_in_prompt"])
    lobs = sorted(pack["close_rollforward"].lob.unique())
    schema = _schema(lobs)
    user = (f"Draft the {y} year-end reserve close commentary from these facts "
            f"(amounts in USD):\n\n{json.dumps(facts, indent=1)}")

    if dry_run:
        out = path("reports") / f"close_{y}_prompt.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"system": SYSTEM_PROMPT, "user": user, "schema": schema}, indent=2))
        return {"status": "dry_run", "prompt_file": str(out), "n_facts": len(facts)}

    if client is None:
        import anthropic
        client = anthropic.Anthropic()

    messages = [{"role": "user", "content": user}]
    usage = {"input_tokens": 0, "output_tokens": 0}
    attempts, errors, response, draft = 0, [], None, None
    for attempt in (1, 2):
        attempts = attempt
        response, draft = _call(client, cfg["model"], cfg["effort"], schema, messages)
        usage["input_tokens"] += getattr(response.usage, "input_tokens", 0) or 0
        usage["output_tokens"] += getattr(response.usage, "output_tokens", 0) or 0
        errors = validate(draft, facts)
        if not errors:
            break
        # Corrective retry: keep the assistant turn unchanged and list the problems
        messages += [
            {"role": "assistant", "content": response.content},
            {"role": "user", "content": "Your draft broke the number rules:\n- " + "\n- ".join(errors)
                                        + "\nReturn the full corrected commentary. Cite every number as "
                                          "{{key}} from the facts; write no digits except four-digit years."},
        ]

    record = {
        "commentary_id": str(uuid.uuid4()),
        "close_year": y,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": getattr(response, "model", cfg["model"]),
        "status": "draft" if not errors else "failed_validation",
        "reviewer": None,
        "reviewed_at": None,
        "rendered_json": json.dumps(render(draft, facts)),
        "raw_json": json.dumps(draft),
        "facts_json": json.dumps(facts),
        "validation_errors": json.dumps(errors),
        "attempts": attempts,
        "input_tokens": usage["input_tokens"],
        "output_tokens": usage["output_tokens"],
        "request_id": getattr(response, "_request_id", None),
    }
    _store(record)
    _audit(record, SYSTEM_PROMPT + user)
    return record


# --------------------------------------------------------------------------- persistence

_COLUMNS = """commentary_id VARCHAR PRIMARY KEY, close_year INTEGER, created_at VARCHAR, model VARCHAR,
    status VARCHAR, reviewer VARCHAR, reviewed_at VARCHAR, rendered_json VARCHAR, raw_json VARCHAR,
    facts_json VARCHAR, validation_errors VARCHAR, attempts INTEGER, input_tokens INTEGER,
    output_tokens INTEGER, request_id VARCHAR"""


def _store(record: dict) -> None:
    with get_connection() as con:
        con.execute(f"CREATE TABLE IF NOT EXISTS close_commentary ({_COLUMNS})")
        cols = ", ".join(record)
        con.execute(f"INSERT INTO close_commentary ({cols}) VALUES ({', '.join('?' * len(record))})",
                    list(record.values()))


def _audit(record: dict, prompt: str) -> None:
    log = path("reports") / "ai_audit_log.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    entry = {k: record[k] for k in ("commentary_id", "close_year", "created_at", "model", "status",
                                    "attempts", "input_tokens", "output_tokens", "request_id")}
    entry["prompt_sha256"] = hashlib.sha256(prompt.encode()).hexdigest()
    entry["facts_sha256"] = hashlib.sha256(record["facts_json"].encode()).hexdigest()
    entry["validation_errors"] = json.loads(record["validation_errors"])
    with open(log, "a") as f:
        f.write(json.dumps(entry) + "\n")


def latest_commentary(close_year: int) -> pd.Series | None:
    try:
        df = query(f"""SELECT * FROM close_commentary WHERE close_year = {int(close_year)}
                       ORDER BY created_at DESC LIMIT 1""")
    except Exception:   # table not created yet
        return None
    return None if df.empty else df.iloc[0]


def approve_commentary(commentary_id: str, reviewer: str) -> None:
    """Human sign-off: only a validated draft can be approved, and a reviewer name is required."""
    reviewer = (reviewer or "").strip()
    if not reviewer:
        raise ValueError("A reviewer name is required to approve commentary.")
    with get_connection() as con:
        status = con.execute("SELECT status FROM close_commentary WHERE commentary_id = ?",
                             [commentary_id]).fetchone()
        if status is None:
            raise ValueError(f"Unknown commentary {commentary_id}")
        if status[0] != "draft":
            raise ValueError(f"Only drafts can be approved (status is {status[0]}).")
        con.execute("UPDATE close_commentary SET status = 'approved', reviewer = ?, reviewed_at = ? "
                    "WHERE commentary_id = ?",
                    [reviewer, datetime.now(timezone.utc).isoformat(timespec="seconds"), commentary_id])
