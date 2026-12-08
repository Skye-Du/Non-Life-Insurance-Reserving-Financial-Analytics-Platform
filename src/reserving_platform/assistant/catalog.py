"""The tables the assistant may query, with business descriptions, rendered as text for the prompt.

Column names and types come from the live database; descriptions and notes are curated here.
Staging tables and AI drafts (close_commentary) are deliberately not exposed.
"""
import pandas as pd

from reserving_platform.database.connection import query

GENERAL_NOTES = """\
- Source: CAS Loss Reserving Database (NAIC Schedule P), US non-life insurers, accident years 1998-2007,
  development lags 1-10. All amounts are in USD THOUSANDS, net of reinsurance, including defence and cost
  containment expenses (so 2424940 means $2.42bn).
- Lines of business (lob code -> name): comauto = Commercial Auto, medmal = Medical Malpractice,
  othliab = Other Liability, ppauto = Private Passenger Auto, prodliab = Product Liability,
  wkcomp = Workers' Compensation. Join dim_line_of_business for names.
- Current valuation: 31 Dec 2007. Cells with calendar_year > 2007 (is_observed = false) are hindsight
  data, used only for backtesting.
- level = 'industry' rows are all modelled (eligible) companies summed per line and have grcode NULL;
  level = 'company' rows are one company. Filter level explicitly; do not add industry and company rows.
- Methods: chain_ladder, bornhuetter_ferguson, cape_cod, mack (mack = chain ladder ultimate plus std error),
  gradient_boosting (machine learning model of development pooled across companies) and ml_blend (weighted
  average of chain_ladder, bornhuetter_ferguson, cape_cod and gradient_boosting; weights learned per line,
  value type and accident-year age) and deep_triangle (DeepTriangle recurrent neural network, Kuo 2019;
  present only once it has been trained).
  value_type: 'paid' or 'incurred' (incurred = reported/case-incurred).
- Model results exist for several valuation years (backtesting). For "current" figures use
  valuation_year = 2007.
- Booked reserve = company's own incurred (case + IBNR) - paid. Prior-year development (PYD) > 0 is
  adverse, < 0 favourable."""

TABLES: dict[str, str] = {
    "dim_line_of_business": "One row per line of business: lob code and lob_name.",
    "dim_company": "One row per company per line: grcode, company_name, data-quality flags.",
    "fact_loss_development": "Grain: lob x grcode x accident_year x development_lag (full 10x10 square). "
                             "Cumulative paid (cum_paid_loss), reported incurred, case reserve, bulk IBNR, "
                             "earned premium (net/direct/ceded). is_observed = known at 31 Dec 2007.",
    "mart_accident_year_summary": "Per company and accident year: position at the 2007 valuation vs at lag 10 "
                                  "(hindsight), including paid loss ratios and booked ultimates.",
    "mart_lob_summary": "Per line and accident year, all companies in the file: premium, paid, loss ratios.",
    "mart_reinsurance": "Per company and accident year: direct, ceded and net earned premium, cession_rate.",
    "mart_calendar_year": "Per company and calendar year (1998-2007): paid and incurred in the year, "
                          "prior_year_development, booked_reserve_end.",
    "model_reserve_results": "Reserving model output. Grain: valuation_year x level x lob x grcode x "
                             "accident_year x value_type x method. latest, premium, cdf, ultimate, ibnr "
                             "(= reserve), elr, std_err, reserve percentiles (p05/p75/p95, Mack only).",
    "model_mack_totals": "Mack totals across accident years per triangle: ibnr, std_err, percentiles.",
    "model_blend_weights": "Learned blend weights per valuation_year x lob x value_type x age_bucket x method "
                           "(weights sum to 1; basis = age group, line or equal fallback; n_obs = observations).",
    "model_ml_importance": "Gradient boosting feature importance at the current valuation, per value_type.",
    "mart_backtest": "model_reserve_results joined to the actual outcome at the horizon lag: actual_ultimate, "
                     "actual_reserve, prediction_error, pct_error, in_mack_90_interval.",
    "mart_backtest_summary": "Backtest errors per valuation_year x level x lob x value_type x method: "
                             "reserve_error_pct (industry), median_abs_error_pct (company).",
    "mart_mack_coverage": "Share of triangles whose actual reserve fell inside Mack's 90% interval.",
    "mart_reserve_adequacy": "At 2007: booked vs hindsight vs model reserves and loss ratios per level x lob "
                             "(x company). reserve_runoff > 0 = booked reserve proved redundant.",
    "close_rollforward": "Year-end close: booked reserve roll-forward per close_year x level x lob x grcode "
                         "(opening, paid_on_prior_years, prior_year_development, new_ay_reserve, closing).",
    "close_ave": "Year-end close: actual vs expected paid/incurred development in the close year (ae_ratio).",
    "close_model_vs_booked": "Year-end close: booked closing reserve vs chain ladder / BF / Cape Cod reserves.",
    "close_exceptions": "Year-end close exceptions: rule, severity, level, lob, grcode, message. "
                        "rule ANOMALY = flagged by the anomaly model.",
    "close_anomalies": "Year-end close anomaly model per company: anomaly_score (higher = more unusual), rank "
                       "among material companies, flagged, drivers (text), the features and their z_ scores.",
}

# Low-cardinality columns whose distinct values are listed in the catalog
ENUM_COLUMNS = {"lob", "level", "method", "value_type", "severity", "rule"}


def allowed_tables() -> set[str]:
    return set(TABLES)


def build_catalog() -> str:
    """Deterministic text description of every exposed table (stable, so it can be prompt-cached)."""
    cols = query("""
        SELECT table_name, column_name, data_type, ordinal_position
        FROM information_schema.columns ORDER BY table_name, ordinal_position
    """)
    present = set(cols.table_name)
    parts = ["# Database catalog (DuckDB SQL)", "", "## General notes", GENERAL_NOTES, "", "## Tables"]
    for table in sorted(TABLES):
        if table not in present:
            continue
        parts += ["", f"### {table}", TABLES[table], "Columns:"]
        for c in cols[cols.table_name == table].itertuples():
            line = f"- {c.column_name} ({c.data_type})"
            if c.column_name in ENUM_COLUMNS:
                vals = query(f"SELECT DISTINCT {c.column_name} AS v FROM {table} ORDER BY 1 LIMIT 20").v
                line += ": " + ", ".join(str(v) for v in vals if pd.notna(v))
            parts.append(line)
    return "\n".join(parts)
