"""Benchmark the Ask-the-data assistant against evals/ask_the_data.yaml.

python -m reserving_platform.assistant.evaluate [--ids id1,id2] [--yes]

Scores
- execution accuracy: the assistant's query result contains every gold column's values
  (column names and row order ignored; numbers within 0.1%, or the same value scaled by 100).
  Decline cases pass when the assistant does not answer.
- grounded answers: share of answered cases whose answer has no unverified numbers.
Results are written to reports/output/eval_ask_the_data_<timestamp>.json.
"""
import argparse
import json
from datetime import datetime

import numpy as np
import pandas as pd
import yaml

from reserving_platform.config import PROJECT_ROOT, get_settings, path
from reserving_platform.database.connection import query

EVAL_FILE = PROJECT_ROOT / "evals" / "ask_the_data.yaml"
# claude-opus-5-5 list prices, USD per million tokens (input, output); cache reads are cheaper
PRICES = {"claude-opus-5-5": (4.0, 20.0)}
EST_TOKENS_PER_CASE = (9000, 1500)


def load_cases(ids: list[str] | None = None) -> list[dict]:
    cases = yaml.safe_load(open(EVAL_FILE))["cases"]
    return [c for c in cases if not ids or c["id"] in ids]


def _column_matches(gold: pd.Series, pred: pd.Series) -> bool:
    if len(gold) != len(pred):
        return False
    g_num, p_num = pd.to_numeric(gold, errors="coerce"), pd.to_numeric(pred, errors="coerce")
    if g_num.notna().all() and p_num.notna().all():
        g, p = np.sort(g_num.to_numpy(float)), np.sort(p_num.to_numpy(float))
        return any(np.allclose(g * scale, p, rtol=1e-3, atol=0.5 if abs(g).max() > 100 else 1e-4)
                   for scale in (1, 100))
    norm = lambda s: sorted(s.astype(str).str.strip().str.lower())   # noqa: E731
    return norm(gold) == norm(pred)


def results_match(gold: pd.DataFrame, pred: pd.DataFrame) -> bool:
    """Every gold column has a matching predicted column (by values), each used at most once."""
    used = set()
    for g in gold.columns:
        hit = next((p for p in pred.columns if p not in used and _column_matches(gold[g], pred[p])), None)
        if hit is None:
            return False
        used.add(hit)
    return True


def grade(case: dict, res) -> dict:
    if case.get("expect") == "decline":
        passed = res.status != "answered"
    else:
        passed = res.status == "answered" and results_match(query(case["gold_sql"]), res.frame())
    return {
        "id": case["id"], "category": case["category"], "question": case["question"],
        "passed": bool(passed), "status": res.status, "sql": res.sql, "answer": res.answer,
        "error": res.error, "sql_attempts": res.sql_attempts,
        "grounded": res.status == "answered" and not res.unverified_numbers,
        "unverified_numbers": res.unverified_numbers,
        "input_tokens": res.input_tokens, "output_tokens": res.output_tokens,
    }


def summarise(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    by_cat = df.groupby("category").passed.agg(["sum", "count"])
    by_cat.loc["TOTAL"] = [df.passed.sum(), len(df)]
    by_cat["accuracy"] = by_cat["sum"] / by_cat["count"]
    return by_cat


def main() -> None:
    from reserving_platform.assistant.ask import ask

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ids", help="comma-separated case ids (default: all)")
    p.add_argument("--yes", action="store_true", help="skip the cost confirmation")
    args = p.parse_args()
    cases = load_cases(args.ids.split(",") if args.ids else None)

    model = get_settings()["ai"]["model"]
    pin, pout = PRICES.get(model, (4.0, 20.0))
    est = len(cases) * (EST_TOKENS_PER_CASE[0] * pin + EST_TOKENS_PER_CASE[1] * pout) / 1e6
    print(f"{len(cases)} cases on {model}: about {len(cases) * 2} API calls, estimated cost ${est:.2f}")
    if not args.yes and input("Run? [y/N] ").strip().lower() != "y":
        return

    rows = []
    for i, case in enumerate(cases, 1):
        res = ask(case["question"], log=False)
        rows.append(grade(case, res))
        print(f"[{i}/{len(cases)}] {'PASS' if rows[-1]['passed'] else 'FAIL'}  {case['id']}"
              + (f"  ({res.error})" if res.error else ""))

    summary = summarise(rows)
    answered = [r for r in rows if r["status"] == "answered"]
    grounded = sum(r["grounded"] for r in answered) / len(answered) if answered else float("nan")
    tokens = (sum(r["input_tokens"] for r in rows), sum(r["output_tokens"] for r in rows))
    cost = (tokens[0] * pin + tokens[1] * pout) / 1e6
    print("\n" + summary.to_string(formatters={"accuracy": "{:.0%}".format}))
    print(f"\nGrounded answers: {grounded:.0%} of answered | tokens {tokens[0]:,} in / {tokens[1]:,} out "
          f"| cost at list price about ${cost:.2f} (before cache discounts)")

    out = path("reports") / f"eval_ask_the_data_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": model, "cases": rows,
                               "summary": summary.reset_index().to_dict("records"),
                               "grounded_share": grounded, "tokens": tokens}, indent=2, default=str))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
