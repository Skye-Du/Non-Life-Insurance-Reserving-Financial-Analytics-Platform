# Non-Life Insurance Reserving & Financial Analytics Platform

End-to-end reserving pipeline on the CAS Loss Reserving Database: raw NAIC Schedule P CSVs → ETL →
DuckDB analytical database → chain ladder, Bornhuetter-Ferguson, Cape Cod and Mack reserving → backtesting
over historical valuations → Streamlit dashboard.

```
 data/raw/*_pos*.csv ─► ETL ─────────────► DuckDB ──────────────────► Reserving models ──► Dashboard
 (6 lines of business)  extract            stg_schedule_p             chain ladder + Mack   overview
                        transform          dim_* / fact_* / mart_*    Cape Cod              triangles
                        validate, load     model_reserve_results ◄────┘                     backtest
                                           mart_backtest (vs actual)
```

## Data

[CAS Loss Reserving Database](https://www.casact.org/publications-research/research/research-resources/loss-reserving-data-pulled-naic-schedule-p),
accident years 1998-2007, lags 1-10, for commercial auto, medical malpractice, other liability,
private passenger auto, product liability and workers' compensation. Amounts in USD thousands.

Each file is a **full 10x10 square**. The platform values everything at **31 Dec 2007**: models only see the
upper triangle (`is_observed`), and the lower triangle is used to **backtest** each method against what
actually emerged. See [docs/data_dictionary.md](docs/data_dictionary.md) for every column.

## Project structure

```
├── config/settings.yaml          # valuation year, line-of-business names, model eligibility rules
├── data/raw/                     # 1. Schedule P CSVs (git-ignored)
├── src/reserving_platform/
│   ├── etl/                      # 2. extract (read and stack files), transform (derive and flag), load
│   ├── database/                 # 3. DuckDB connection and SQL runner
│   ├── modelling/                # 4. triangles.py, methods.py (CL, BF, Cape Cod, Mack), run_models.py
│   ├── close/                    #    year-end close pack (pack.py) and AI commentary (commentary.py)
│   └── reporting/kpis.py         #    queries used by the dashboard
├── sql/
│   ├── marts/                    # 3. dims, fact, summaries, reinsurance, calendar year (run by the ETL)
│   └── models/                   #    backtest and reserve adequacy views (run after modelling)
├── dashboard/                    # 5. app.py (overview), pages/ (triangles, backtest, reinsurance & financials, close pack)
├── tests/                        #    ETL and modelling unit tests
├── notebooks/  docs/  reports/
└── Makefile
```

## Quick start

```bash
make install     # into an activated Python >= 3.10 virtualenv
make etl         # CSV -> DuckDB  (data/processed/reserving.duckdb)
make model       # fit models at industry and company level
make close       # year-end close pack (add AI commentary: make close-ai)
make dashboard   # http://localhost:8501
make test
```

## Modelling

| | |
|---|---|
All methods live in [methods.py](src/reserving_platform/modelling/methods.py) and share one development step:
volume-weighted all-year age-to-ultimate factors (CDFs), no tail factor.

| Method | Ultimate | Notes |
|---|---|---|
| **Chain ladder** (deterministic) | `latest × CDF` | |
| **Bornhuetter-Ferguson** | `latest + ELR × premium × (1 − 1/CDF)` | A priori ELR per line = industry chain ladder ultimate / premium over the 3 oldest accident years at that valuation (or fixed via `apriori_override`) |
| **Cape Cod** | as BF | ELR estimated per triangle: `Σ latest / Σ (premium / CDF)` |
| **Mack chain ladder** | chain ladder | Mack (1993) standard error per accident year and in total; 5th/75th/95th percentiles assume a lognormal reserve |

| | |
|---|---|
| **Levels** | *industry*: all eligible companies summed per line; *company*: one triangle per company per line |
| **Bases** | paid (`CumPaidLoss`) and reported incurred (`IncurredLosses - BulkLoss`) |
| **Eligibility** | companies with positive premium and all 10 accident years (configurable in `settings.yaml`) |

### Backtesting over historical valuations

Every method is re-run as at each year-end in `valuation_years` (2002-2007), using only the cells known
at that date (`calendar_year <= V`). At valuation V the triangle is (V − 1997) × (V − 1997), so methods
project to lag V − 1997. The actual outcome at that lag comes from the later diagonals of the full square.

- `mart_backtest`: predicted vs actual for each valuation, level, line, company, accident year and method
- `mart_backtest_summary`: total reserve error (industry) and median absolute error (company)
- `mart_mack_coverage`: share of triangles whose actual reserve fell inside Mack's 90% interval

## Reinsurance & financial analytics

Dashboard page **Reinsurance & Financials** (`dashboard/pages/3_Reinsurance_and_Financials.py`):

| Tab | Content | Source |
|---|---|---|
| Financial performance | Booked vs hindsight vs chain ladder loss ratio by accident year; prior-year reserve development by calendar year | `mart_accident_year_summary`, `mart_calendar_year` |
| Reserve adequacy | Booked and modelled reserves vs the hindsight reserve, by line; distribution of company reserve run-off | `mart_reserve_adequacy` |
| Reinsurance | Net vs ceded premium, cession rate by line, cession rate vs net loss ratio volatility by company | `mart_reinsurance` |

Definitions:
- **Booked reserve**: company's own incurred (case + bulk/IBNR) − paid at the valuation.
- **Hindsight reserve**: the company's booked ultimate re-estimated at lag 10 − paid at the valuation.
  Booked − hindsight = **reserve run-off** (positive = redundant).
- **Prior-year development**: change in booked incurred during a calendar year on earlier accident years.

Limits of the data: Schedule P losses are **net of reinsurance only**, so reinsurance is analysed on the
premium side (no gross loss ratios or recoveries). There is no expense data, so no combined ratio.
`PostedReserves2007` is not used: it varies by line for the same company and does not reconcile to the
booked reserves in the triangles.

## Year-end close pack and AI commentary

`make close` (or the **Close Pack** dashboard page) builds the reserve close for a year-end
(`close.close_year`, default 2007) using only data known at that date:

| Section | What it shows | Table |
|---|---|---|
| Reserve roll-forward | Opening booked reserve − paid on prior years + prior-year development + new accident year = closing (reconciles exactly) | `close_rollforward` |
| Actual vs expected | Paid and incurred development in the year vs one year of the prior year-end chain ladder | `close_ave` |
| Model vs booked | Booked closing reserve vs chain ladder, BF and Cape Cod indications | `close_model_vs_booked` |
| Exceptions | Rule-based flags with severity: adverse PYD, AvE deviations, booked below all models, large reserve swings | `close_exceptions` |

Thresholds and materiality live under `close:` in `config/settings.yaml`.

**AI commentary** (`make close-ai`, or *Generate new draft* on the dashboard) asks Claude
(`claude-opus-5-5`, set under `ai:`) to draft the close narrative. Safeguards:

1. **Numbers come from the data.** Claude gets the close figures as keyed facts and must cite each one as
   `{{key}}`; the code inserts the value. Any digit typed by the model (except a year) or unknown key fails
   validation, triggering one corrective retry; a second failure is stored as `failed_validation`.
2. **Human sign-off.** Every commentary is saved as a `draft` in `close_commentary`; it becomes `approved` only
   when a named reviewer confirms it on the dashboard.
3. **Audit trail.** Each call is logged to `reports/output/ai_audit_log.jsonl` (model, request id, tokens,
   prompt and facts hashes, validation result).

Setup: `make install` (installs the `anthropic` SDK), then `export ANTHROPIC_API_KEY=...`.
`python -m reserving_platform.close.run_close --dry-run` writes the exact prompt to `reports/output/`
without calling the API. The rest of the platform works without a key. The CAS data is public, so no
confidential information is sent; a run uses about 7k input tokens.

## Roadmap

- [ ] Bootstrap ODP reserve distributions and checks on how well those ranges are calibrated
- [ ] Diagnostics: residual plots, calendar-year effects, paid/incurred ratio checks
- [ ] Compare against posted reserves (`PostedReserves2007`)
- [ ] Exportable PDF/Excel reserve report
