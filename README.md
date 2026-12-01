# Non-Life Insurance Reserving & Financial Analytics Platform

End-to-end pipeline: raw insurance CSVs → ETL → analytical database → actuarial reserving models → reporting dashboard.

```
 data/raw/*.csv ──► ETL (pandas) ──► DuckDB ──────────────► Reserving models ──► Dashboard
                    extract           stg_*  (staging)      chain ladder         (Streamlit)
                    transform         mart_* (marts)        Mack, BF
                    load              model_* (results) ◄───┘
```

## Project structure

```
├── config/settings.yaml          # paths, file names, model parameters
├── data/
│   ├── raw/                      # 1. original CSVs (never edited, git-ignored)
│   ├── interim/                  #    intermediate outputs
│   ├── processed/                #    DuckDB database file
│   └── external/                 #    reference data (e.g. industry loss ratios)
├── src/reserving_platform/
│   ├── config.py
│   ├── etl/                      # 2. ETL pipeline: extract.py, transform.py, load.py, pipeline.py
│   ├── database/                 # 3. analytical database connection and helpers
│   ├── modelling/                # 4. actuarial modelling: triangles.py, methods.py, run_models.py
│   └── reporting/                #    KPI queries shared by the dashboard and reports
├── sql/
│   ├── ddl/                      # 3. target star schema (dim_*, fact_*)
│   └── marts/                    #    reporting and model-input tables, rebuilt on each ETL run
├── dashboard/                    # 5. reporting dashboard (Streamlit, multi-page)
├── notebooks/                    #    exploration and analysis
├── reports/output/               #    exported reports and charts
├── tests/
├── docs/                         #    methodology notes and data dictionary
├── Makefile
└── pyproject.toml
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
make install
# put claims.csv / policies.csv in data/raw/ (names set in config/settings.yaml)
make etl         # CSV -> DuckDB
make model       # triangles + reserving methods -> model_reserve_results
make dashboard   # open the dashboard
make test
```

## Database layers

| Layer   | Prefix    | Built by                     | Purpose                                 |
|---------|-----------|------------------------------|-----------------------------------------|
| Staging | `stg_`    | `etl/load.py`                | Cleaned, typed copy of raw files        |
| Marts   | `mart_`   | `sql/marts/*.sql`            | Development data, loss ratios, KPIs     |
| Results | `model_`  | `modelling/run_models.py`    | Ultimates, IBNR and std errors by method |

## Roadmap

- [ ] Add the dataset and update column mappings in `etl/transform.py`
- [ ] Data quality checks (nulls, negative payments, date ordering)
- [ ] Premium/exposure mapping → loss ratios, Bornhuetter-Ferguson
- [ ] Incurred triangles, tail factors, actual-vs-expected
- [ ] Bootstrap ODP for reserve distributions
- [ ] Dashboard pages: reserve summary, method comparison, KPI trends
