# Data Dictionary

Source: [CAS Loss Reserving Database](https://www.casact.org/publications-research/research/research-resources/loss-reserving-data-pulled-naic-schedule-p)
(NAIC Schedule P, Part 1), accident years 1998-2007, development lags 1-10. Amounts are in USD thousands,
net of reinsurance, and include defence and cost containment (DCC) expenses.

## Raw files (`data/raw/`)

One file per line of business. The line is taken from the file name prefix:
`comauto`, `medmal`, `othliab`, `ppauto`, `prodliab`, `wkcomp`.

| Raw column | Staged as | Description |
|---|---|---|
| GRCODE | grcode | NAIC company/group code |
| GRNAME | company_name | Company/group name |
| AccidentYear | accident_year | Accident year (origin) |
| DevelopmentYear | calendar_year | Calendar year of the valuation |
| DevelopmentLag | development_lag | `calendar_year - accident_year + 1` (1-10) |
| IncurredLosses | incurred_loss | Incurred losses and DCC at year end, **including bulk & IBNR** |
| CumPaidLoss | cum_paid_loss | Cumulative paid losses and DCC |
| BulkLoss | bulk_ibnr | Bulk and IBNR reserves |
| EarnedPremDIR | earned_prem_direct | Earned premium, direct and assumed |
| EarnedPremCeded | earned_prem_ceded | Earned premium ceded |
| EarnedPremNet | earned_prem_net | Net earned premium |
| Single | is_single_entity | 1 = single company, 0 = group |
| PostedReserves2007 | posted_reserves_2007 | Posted reserves in 2007 (Underwriting & Investment Exhibit) |

## Derived fields (`etl/transform.py`)

| Field | Definition |
|---|---|
| reported_incurred | `incurred_loss - bulk_ibnr` (case-incurred basis used for incurred triangles) |
| case_reserve | `reported_incurred - cum_paid_loss` |
| incr_paid_loss | Paid in the development period |
| is_observed | `calendar_year <= 2007`: known at valuation (upper triangle). Later cells are kept only for backtesting |
| dq_negative_paid | Cumulative paid < 0 |
| dq_negative_case_reserve | Case reserve < 0 |
| dq_nonpositive_premium | Company's total net earned premium <= 0 |
| dq_incomplete_triangle | Company has fewer than 10 accident years |

## Database tables (`data/processed/reserving.duckdb`)

| Table | Grain | Built by |
|---|---|---|
| stg_schedule_p | lob x company x accident year x lag | ETL |
| dim_line_of_business | lob | `sql/marts/01` |
| dim_company | lob x company (with data-quality flags) | `sql/marts/02` |
| fact_loss_development | lob x company x accident year x lag | `sql/marts/03` |
| mart_accident_year_summary | lob x company x accident year: position at 2007 vs at lag 10 | `sql/marts/04` |
| mart_lob_summary (view) | lob x accident year, all companies | `sql/marts/05` |
| mart_reinsurance | lob x company x accident year: direct / ceded / net premium, cession rate, premium flags | `sql/marts/06` |
| mart_calendar_year | lob x company x calendar year: paid and incurred in year, prior-year development, booked reserve | `sql/marts/07` |
| model_reserve_results | valuation year x level x lob x company x accident year x value type x method | `run_models.py` |
| model_mack_totals | valuation year x level x lob x company x value type: total Mack reserve, std error, percentiles | `run_models.py` |
| mart_backtest (view) | model results joined to the actual outcome at the valuation's horizon lag | `sql/models/01` |
| mart_backtest_summary (view) | valuation x level x lob x value type x method: reserve errors | `sql/models/02` |
| mart_mack_coverage (view) | valuation x level x lob x value type: Mack 90% interval coverage | `sql/models/03` |
| close_rollforward | close year x level x lob x company: booked reserve roll-forward | `close/pack.py` |
| close_ave | close year x level x lob x company x value type: actual vs expected development | `close/pack.py` |
| close_model_vs_booked | close year x level x lob x company: booked vs model reserves | `close/pack.py` |
| close_exceptions | close year: rule, severity, level, lob, company, message | `close/pack.py` |
| close_anomalies | close year x company: anomaly features, robust z-scores (z_*), anomaly_score, rank, flagged, drivers | `close/anomaly.py` |
| close_anomaly_validation | close year x group: hindsight run-off of flagged vs other material companies | `close/anomaly.py` |
| close_commentary | one row per AI draft: status (draft / approved / failed_validation), reviewer, rendered text, facts | `close/commentary.py` |
| model_blend_weights | valuation x lob x value type x age bucket x method: learned blend weight, n_obs, basis (age group / line / equal) | `modelling/blend.py` |
| model_ml_importance | current valuation x value type x feature: gradient boosting permutation importance | `modelling/ml.py` |
| model_ml_projections | current valuation: projected future cells (level x lob x company x value type x method x accident year x lag) for the ML methods | `modelling/run_models.py` |
| model_deep_results | DeepTriangle results (same layout as model_reserve_results), copied into it by `make deep` and `make model` | `modelling/deep_triangle.py` |
| model_deep_projections | current valuation: DeepTriangle projected future cells | `modelling/deep_triangle.py` |
| model_deep_history | valuation x network x epoch: hold-out loss during training | `modelling/deep_triangle.py` |
| mart_reserve_adequacy (view) | level x lob x company at the current valuation: booked, hindsight and modelled reserves and loss ratios | `sql/models/04` |

### model_reserve_results columns

| Column | Description |
|---|---|
| valuation_year | Year-end the triangle was valued at (only cells with calendar_year <= this were used) |
| level | `industry` (all eligible companies summed per line) or `company` |
| method | `chain_ladder`, `bornhuetter_ferguson`, `cape_cod`, `mack`, `gradient_boosting`, `ml_blend`, `deep_triangle` (machine learning; elr is empty and cdf = ultimate / latest) |
| latest | Losses to date (latest diagonal) |
| premium | Net earned premium for the accident year |
| ultimate / ibnr | Projected ultimate (to the valuation's horizon lag) and reserve = ultimate − latest |
| elr | Expected loss ratio used (BF a priori, Cape Cod estimate) |
| std_err | Mack standard error of the reserve |
| reserve_p05 / p75 / p95 | Lognormal reserve percentiles from Mack mean and std error |
