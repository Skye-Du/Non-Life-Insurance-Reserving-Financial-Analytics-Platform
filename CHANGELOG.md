# What's new

## 0.11 - 8 Dec 2026
- **DeepTriangle**: the neural network reserving method of Kuo (2019), trained on all companies. It appears with
  the other methods once trained (`make deep`). In the backtest it was the most accurate method on medical
  malpractice and other liability paid reserves.

## 0.10 - 8 Dec 2026
- **Anomaly detection in the close pack**: a machine learning model flags companies whose movements in the
  year are unusual for their line, with the reasons in plain words (new tab *Unusual patterns (ML)*,
  rule ANOMALY in Exceptions).
- Hindsight check: companies the model flagged saw large later reserve run-off as often as those with
  high-severity rule exceptions, from a tenth as many flags. Most were also flagged by a rule, so the main
  use is deciding which of those to review first.

## 0.9 - 7 Dec 2026
- **Machine learning reserving methods**: gradient boosting (development learned across all companies)
  and a learned blend of chain ladder, BF, Cape Cod and gradient boosting. Both appear everywhere the other
  methods do, including the backtest. In the backtest the blend had the lowest average industry error on
  both paid and incurred.
- Method Backtest page: blend weights by accident-year age and the gradient boosting model's main drivers.
- Two Ask the Data benchmark questions on the ML methods (25 in total).

## 0.8 - 4 Dec 2026
- **Executive Summary** page: six key messages with headline figures, small charts and links to the detail,
  the approved close commentary, and a Markdown download for executive packs.

## 0.7 - 4 Dec 2026
- **User guide** (`docs/user_guide.md`) and a **How to read this page** panel on every page.
- **Give feedback** form in the sidebar of every page.
- Automatic checks (CI) on every change: code style, unit tests and a full pipeline run on synthetic data.

## 0.6 - 4 Dec 2026
- **Ask the Data**: plain-English questions answered with read-only SQL; every figure checked against
  the query result. Benchmark of 23 questions (`make eval-assistant`).

## 0.5 - 4 Dec 2026
- **Year-end Reserve Close Pack**: reserve roll-forward, actual vs expected, model vs booked, exceptions.
- **AI close commentary** with numbers inserted from the data and reviewer sign-off.
- Fix: erratic company triangles no longer produce extreme Bornhuetter-Ferguson reserves.

## 0.4 - 4 Dec 2026
- **Reinsurance & Financial Analytics**: financial performance, reserve adequacy, reinsurance,
  quota share and reserve sensitivity scenarios.
- Projected future development in the triangles, by method.

## 0.3 - 4 Dec 2026
- Bornhuetter-Ferguson, Mack reserve ranges and backtesting over 2002-2007 valuations.

## 0.2 - 2 Dec 2026
- CAS Schedule P data pipeline, chain ladder and Cape Cod, first dashboard.
