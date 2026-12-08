# Non-Life Insurance Reserving & Financial Analytics Platform

[![CI](https://github.com/Skye-Du/Non-Life-Insurance-Reserving-Financial-Analytics-Platform/actions/workflows/ci.yml/badge.svg)](https://github.com/Skye-Du/Non-Life-Insurance-Reserving-Financial-Analytics-Platform/actions/workflows/ci.yml)

End-to-end reserving pipeline on the CAS Loss Reserving Database: raw NAIC Schedule P CSVs → ETL →
DuckDB analytical database → chain ladder, Bornhuetter-Ferguson, Cape Cod and Mack reserving, plus machine
learning (gradient boosting and a learned blend of methods) → backtesting
over historical valuations → Streamlit dashboard.

```
 data/raw/*_pos*.csv ─► ETL ─────────────► DuckDB ──────────────────► Reserving models ──► Dashboard
 (6 lines of business)  extract            stg_schedule_p             chain ladder + Mack   overview
                        transform          dim_* / fact_* / mart_*    Cape Cod              triangles
                        validate, load     model_reserve_results ◄────┘                     backtest
                                           mart_backtest (vs actual)
```

**Using the dashboard?** Start with the [user guide](docs/user_guide.md). Every page also has a
*How to read this page* panel and a *Give feedback* form; changes are listed in [CHANGELOG.md](CHANGELOG.md).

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
│   ├── assistant/                #    Ask the data: catalog, SQL guard, workflow, benchmark runner
│   └── reporting/kpis.py         #    queries used by the dashboard
├── sql/
│   ├── marts/                    # 3. dims, fact, summaries, reinsurance, calendar year (run by the ETL)
│   └── models/                   #    backtest and reserve adequacy views (run after modelling)
├── dashboard/                    # 5. app.py (overview), pages/ (executive summary, triangles, backtest,
│                                 #    reinsurance & financials, close pack, ask the data)
├── evals/                        #    benchmark questions for the Ask-the-data assistant
├── tests/                        #    ETL and modelling unit tests
├── docs/                         #    user guide (also shown in-app) and data dictionary
├── .github/workflows/ci.yml      #    CI: lint + tests on every push and pull request
├── notebooks/  reports/
└── Makefile
```

## Quick start

```bash
make install     # into an activated Python >= 3.10 virtualenv
make etl         # CSV -> DuckDB  (data/processed/reserving.duckdb)
make model       # fit models at industry and company level
make deep        # optional: DeepTriangle neural network (pip install -e ".[deep]" first; ~11 min)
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

### Machine learning methods

Both run at every valuation and appear in the backtest, dashboard and Ask the Data like the other methods.

| Method | How it works | Code |
|---|---|---|
| **Gradient boosting** (`gradient_boosting`) | One scikit-learn `HistGradientBoostingRegressor` per basis predicts next year's incremental loss ratio from line, development year, company size, paid and incurred loss ratio to date, last year's development and the company's and line's usual development. It is trained on all companies at once (small companies borrow strength), weighted by premium and projected year by year to the horizon. | [ml.py](src/reserving_platform/modelling/ml.py) |
| **Learned blend** (`ml_blend`) | Weighted average of chain ladder, BF, Cape Cod and gradient boosting. Weights (≥ 0, sum to 1, shrunk towards equal) are fitted per line, basis and accident-year age on how well each method, re-run as at V−1 to V−3, predicted the development known at V. | [blend.py](src/reserving_platform/modelling/blend.py) |

**No leakage.** Both use only cells with `calendar_year <= V`. Gradient boosting's company and line averages
leave out each training row's own target (unit tested). The blend never uses hindsight beyond V; this is why
three extra valuations (1999-2001) are fitted, without Mack, for the 2002 weights.

**Backtest result** (mean absolute industry reserve error over the 2002-2007 valuations, all six lines):

| Basis | Chain ladder | BF | Cape Cod | Gradient boosting | Learned blend |
|---|---|---|---|---|---|
| Paid | 17.9% | 11.2% | 9.6% | 7.6% | **7.2%** |
| Incurred | 24.0% | 19.2% | 19.8% | 22.6% | **13.4%** |

Gradient boosting does well on paid and is the most accurate method for individual companies on paid
(median error 34% vs 44-50%). It is weak on incurred, where case reserving practice varies by company. The blend
learns to lean away from it there, which is the case for blending rather than picking one model. The
dashboard's Method Backtest page shows the weights and the model's feature importance. Settings are under
`modelling.machine_learning` in `settings.yaml`. They were not tuned on the backtest.

### DeepTriangle (neural network)

[deep_triangle.py](src/reserving_platform/modelling/deep_triangle.py) implements DeepTriangle
(Kuo, 2019, *Risks* 7(3) 97), which was developed on the earlier release of this same CAS data. A GRU encoder reads
each accident year's incremental paid and case reserves (as loss ratios) up to its current age. A GRU decoder,
fed company and line embeddings, predicts every remaining development year. Two output heads predict paid and
case reserves, so incurred = paid + case. The loss is masked squared error on observed targets only. Training
uses early stopping on a hold-out of companies, and the result averages 5 networks.

- **Optional dependency.** Install it with `pip install -e ".[deep]"` and train with `make deep` (about 11 minutes on
  a laptop CPU for six valuations). Results go to `model_deep_results` and are merged into
  `model_reserve_results`; `make model` keeps them. Pages show DeepTriangle only once it has been trained.
- **Differences from the paper.** One network covers all six lines, with a line embedding, instead of one per line.
  Layers are smaller (32 units). The loss is weighted by sqrt(premium). The paper averaged 100 networks; this
  averages 5. Single networks vary by up to 40 points on a line, so averaging matters.
- **No leakage.** Training samples cut each accident year at every observed age, using cells up to the
  valuation only.
- **Intel Macs.** PyTorch's last macOS x86 build is 2.2.2, made for NumPy 1. It still runs here because
  arrays are passed as lists when the NumPy bridge is unavailable. Expect a NumPy warning on import.

| Mean abs. error, 2002-2007 | Chain ladder | Cape Cod | Gradient boosting | Learned blend | DeepTriangle |
|---|---|---|---|---|---|
| Industry paid | 17.9% | 9.6% | 7.6% | **7.2%** | 7.3% |
| Industry incurred | 24.0% | 19.8% | 22.6% | **13.4%** | 20.3% |
| Company paid (median) | 50.5% | 44.0% | **34.4%** | 35.1% | 35.4% |
| Company incurred (median) | 79.9% | 80.2% | 93.8% | 81.8% | **75.9%** |

DeepTriangle is the most accurate method on industry paid for medical malpractice (2.9%) and other liability
(5.5%), and the best on company-level incurred. It is weak on product liability (17.7% paid, 38.2% incurred).
DeepTriangle is not yet part of the learned blend: adding it would mean training it at three more valuations.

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
| Exceptions | Rule-based flags with severity: adverse PYD, AvE deviations, booked below all models, large reserve swings, plus ANOMALY flags | `close_exceptions` |
| Unusual patterns (ML) | Isolation Forest anomaly scores, drivers and a hindsight check | `close_anomalies`, `close_anomaly_validation` |

Thresholds and materiality live under `close:` in `config/settings.yaml`.

### Anomaly detection

The rules test one measure at a time. [anomaly.py](src/reserving_platform/close/anomaly.py) also looks at
each company's movements in the close year together and flags the combinations that are rare for its line.
- **Features:** nine per company, all known at the close: PYD, reserve change, paid and incurred A/E gaps,
  paid-to-incurred shift at equal ages, IBNR-share shift, new accident year loss ratio vs the company's usual,
  premium change, and accident years whose paid went down.
- **Scaling:** each feature becomes a robust z-score within its line (median and MAD), with a minimum scale
  so immaterial moves never look extreme. One scikit-learn `IsolationForest` then covers all lines.
- **Flags:** the most unusual 5% of material companies get an `ANOMALY` exception (medium severity), with
  the measures furthest from the line's typical company written out as drivers.

**Hindsight check** (`close_anomaly_validation`, written by `make close`, close years 2003-2007). This uses
data after each close, so it checks the model and is not an input to it. The outcome measured is the share of
material companies whose booked reserve differed from the hindsight reserve (booked incurred at development
year 10) by more than 20%:

| Group | Company-years | Run-off beyond ±20% | Median abs. run-off |
|---|---|---|---|
| Flagged by anomaly model | 56 | 55% | 22% |
| High-severity rule exception | 539 | 54% | 22% |
| Neither | 519 | 45% | 18% |

The anomaly model finds companies as likely to see large run-off as the high-severity rules do, with
about a tenth of the flags. Only 6 of the 56 flagged company-years had no high-severity rule exception, so its
main value is ranking: it picks out the most unusual of the roughly 100 companies a year that the rules flag,
with reasons. The signal is moderate and the flagged sample is small, so treat it as a way to prioritise
review, not a predictor of reserve deficiency.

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

## Ask the data

The **Ask the Data** dashboard page answers plain-English questions about the database. It is a
fixed three-step workflow, not a free-running agent:

1. Claude writes one SQL query from the question and a catalog of the allowed tables
   ([catalog.py](src/reserving_platform/assistant/catalog.py)), or declines if the data cannot answer it.
2. The query is checked and run in a sandbox ([sql_guard.py](src/reserving_platform/assistant/sql_guard.py)):
   SELECT only, one statement, allowlisted tables (no staging tables or AI drafts), no file or system
   functions, then a DuckDB connection that is read-only with external access disabled, a 200-row and
   15-second limit. A rejected or failing query gets one corrected retry.
3. Claude answers from the result only; every number in the answer is matched against the result
   (allowing unit changes such as thousands to $bn) and anything unmatched is flagged to the user.

The SQL, the result table and the token use are shown with every answer, follow-up questions use the
last three questions as context, and questions and thumbs-up/down feedback are logged to
`reports/output/assistant_log.jsonl`.

**Benchmark.** [evals/ask_the_data.yaml](evals/ask_the_data.yaml) holds 25 questions with gold SQL across
lookups, model results (including the ML methods), backtesting, financials, the close pack and reinsurance, plus four the assistant
must decline (off-topic, a forecast, gross data that does not exist, a delete request).
`make eval-assistant` runs them (about 50 API calls; the runner prints a cost estimate and asks before
starting) and reports execution accuracy by category and the share of grounded answers.

## Development and CI

```bash
make lint                      # ruff (rules in pyproject.toml)
make test                      # all tests, including the end-to-end pipeline test
pytest -m "not e2e"            # unit tests only (about 5 seconds)
```

[CI](.github/workflows/ci.yml) runs the linter and the full test suite on Python 3.10 and 3.12 for every
push to `main` and every pull request. The CAS data is not in the repository, so
[tests/test_pipeline_e2e.py](tests/test_pipeline_e2e.py) generates synthetic Schedule P files
([tests/synthetic.py](tests/synthetic.py)) and runs ETL, all models, the close pack and every dashboard page
in a temporary folder (paths are redirected with `RESERVING_PATH_<KEY>` environment variables). AI features
are tested with a fake client, so CI needs no API key. [tests/test_docs.py](tests/test_docs.py) fails if a
page's help panel has no matching section in the user guide.

## Roadmap

- [ ] DeepTriangle in the learned blend; more networks in the average
- [ ] Anomaly detection on individual triangle cells (data quality at load time)
- [ ] Uncertainty ranges for the ML methods (quantile gradient boosting or bootstrap)
- [ ] Bootstrap ODP reserve distributions and checks on how well those ranges are calibrated
- [ ] Diagnostics: residual plots, calendar-year effects, paid/incurred ratio checks
- [ ] Compare against posted reserves (`PostedReserves2007`)
- [ ] Exportable PDF/Excel reserve report
