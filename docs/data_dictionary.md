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
| model_reserve_results | level x lob x company x accident year x value type x method | `run_models.py` |
| mart_backtest (view) | model results joined to actual lag-10 outcome | `sql/models/01` |
