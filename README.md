# Non-Life Insurance Reserving & Financial Analytics Platform

End-to-end reserving pipeline on the CAS Loss Reserving Database: raw NAIC Schedule P CSVs → ETL →
DuckDB analytical database → chain ladder / Mack / Cape Cod reserving → Streamlit dashboard with backtesting.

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
│   ├── modelling/                # 4. triangles.py, methods.py (chain ladder + Mack, Cape Cod), run_models.py
│   └── reporting/kpis.py         #    queries used by the dashboard
├── sql/
│   ├── marts/                    # 3. dims, fact, accident-year and line summaries (run by the ETL)
│   └── models/                   #    backtest view (run after modelling)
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
| **Levels** | *industry*: all eligible companies summed per line; *company*: one triangle per company per line |
| **Bases** | paid (`CumPaidLoss`) and reported incurred (`IncurredLosses - BulkLoss`) |
| **Methods** | volume-weighted chain ladder with Mack standard errors; Cape Cod with net earned premium as exposure |
| **Eligibility** | companies with positive premium and all 10 accident years (configurable in `settings.yaml`) |
| **Backtest** | projected ultimate vs actual at lag 10. No tail factor is applied, so lag 10 is the like-for-like comparison |

## Roadmap

- [ ] Bornhuetter-Ferguson with a priori loss ratios from industry results
- [ ] Bootstrap ODP reserve distributions and checks on how well those ranges are calibrated
- [ ] Diagnostics: residual plots, calendar-year effects, paid/incurred ratio checks
- [ ] Compare against posted reserves (`PostedReserves2007`)
- [ ] Exportable PDF/Excel reserve report
