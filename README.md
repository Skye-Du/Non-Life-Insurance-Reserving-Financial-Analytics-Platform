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
│   └── reporting/kpis.py         #    queries used by the dashboard
├── sql/
│   ├── marts/                    # 3. dims, fact, accident-year and line summaries (run by the ETL)
│   └── models/                   #    backtest views (run after modelling)
├── dashboard/                    # 5. app.py (overview), pages/ (triangles, backtest)
├── tests/                        #    ETL and modelling unit tests
├── notebooks/  docs/  reports/
└── Makefile
```

## Quick start

```bash
make install     # into an activated Python >= 3.10 virtualenv
make etl         # CSV -> DuckDB  (data/processed/reserving.duckdb)
make model       # fit models at industry and company level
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

## Roadmap

- [ ] Bootstrap ODP reserve distributions and checks on how well those ranges are calibrated
- [ ] Diagnostics: residual plots, calendar-year effects, paid/incurred ratio checks
- [ ] Compare against posted reserves (`PostedReserves2007`)
- [ ] Exportable PDF/Excel reserve report
