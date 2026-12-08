# Reserving Analytics Platform: User Guide

For finance and actuarial colleagues using the dashboard. No coding needed.
Each dashboard page has a **How to read this page** panel that shows its section of this guide.

## Getting started

1. Open the dashboard (your administrator runs `make dashboard`; it opens at http://localhost:8501).
2. Pick a page from the left-hand menu. Most pages have filters in the sidebar: **line of business**,
   **company** ("All companies" = the industry total of all modelled companies) and **loss basis** (paid or incurred).
3. Every chart has a **Table view** below it with the exact figures, for copying into a report.

What the data is: US non-life insurers' Schedule P filings (CAS Loss Reserving Database), accident years
1998-2007, valued at **31 December 2007**. Amounts are **USD thousands, net of reinsurance**. The files also
contain what actually happened after 2007; the platform hides this from the models and uses it only to
check them ("hindsight" or "actual").

**Common tasks**

| I want to... | Go to |
|---|---|
| Get the key messages for leadership on one page | Executive Summary |
| See the reserve estimate for a line or company | Reserve Overview |
| Inspect the development data behind an estimate | Loss Development Triangles |
| Know which method to trust for a line | Method Backtest |
| Check whether booked reserves were adequate | Reinsurance & Financial Analytics, *Reserve adequacy* tab |
| Prepare the year-end reserve close | Year-end Reserve Close Pack |
| Get a quick figure without building a report | Ask the Data |

## Executive Summary

**What it answers:** the five or six things leadership needs to know about the reserving position, on one page.

**How to read it**
- The top row gives the headline figures: booked reserve, prior-year development, how adequate booked
  reserves proved in hindsight, and the number of high-severity close exceptions.
- Each numbered card is one key message: a headline figure, one or two sentences, a small chart and a link
  to the page with the detail. The messages are written by the platform from the data, not by AI, and
  update when the data or close year changes.
- *Reserving committee commentary* shows the AI-drafted close commentary only after a reviewer has
  approved it on the Close Pack page.
- **Download summary** saves the page as a Markdown file for an executive pack or email.

**Watch out for:** "hindsight" uses the companies' own estimates at development year 10. The method and
range messages come from backtesting 2002-2007 and describe this data, not a general rule.

## Reserve Overview

**What it answers:** how much reserve each method indicates for the selected line or company, and how
uncertain the estimate is.

**How to read it**
- *Point estimates*: losses to date and the reserve under chain ladder, Bornhuetter-Ferguson (BF), Cape Cod and
  the two machine learning (ML) methods: gradient boosting and the learned blend (see Method Backtest).
- *Reserve uncertainty (Mack)*: the standard error and the 75th / 95th percentile reserve. The 95th percentile
  is a "1 in 20 bad outcome", not a worst case.
- *Reserve by accident year*: bars per method; the whiskers on the chain ladder bars are Mack's 90% range.
  The grey dotted line is what was actually needed (hindsight).

**Watch out for:** methods project to development year 10 with no tail, so long-tailed lines (product
liability, workers' compensation) are understated. Mack's ranges proved too narrow in testing (see Method Backtest).

## Loss Development Triangles

**What it answers:** what the claims development data looks like, and how each method fills in the future.

**How to read it**
- Rows are accident years, columns are development years (1 = the year the accidents happened).
- Choose a method under **Future development** to fill the empty lower-right part of the triangle. Shaded,
  italic cells are projections; plain cells are known data. **Actual outcome (hindsight)** shows what really happened.
- *Age-to-age factors* show how much losses grew from one development year to the next; the
  volume-weighted average is what chain ladder uses.

**Watch out for:** erratic factors (very large or below 1) usually mean a small company or a data issue;
prefer the industry view or BF / Cape Cod there.

## Method Backtest

**What it answers:** which reserving method would have been most accurate, line by line, if it had been
used at each year-end from 2002 to 2007.

**How to read it**
- *Reserve error by valuation year*: 0% is perfect; above 0% the method over-reserved, below 0% it under-reserved.
- *Error by line*: the same at one valuation year (use the slider).
- *Mack calibration*: how often the actual outcome fell inside Mack's 90% range. Well calibrated is about 90%.
- *Machine learning methods*: **gradient boosting** learns how claims develop from all companies at once.
  The **learned blend** is a weighted average of the four other methods. The weights chart shows how much
  it trusts each method for young and mature accident years. The weights are learned only from data known at
  that year-end. *What drives the gradient boosting model* lists the inputs it relies on most.
- **DeepTriangle** (if your administrator has trained it) is a neural network from the actuarial research
  literature (Kuo, 2019). It reads each accident year's development so far and predicts the rest, for paid and
  case reserves together.

**Watch out for:** a method that wins on one line can fail on another (chain ladder is strong on private
passenger auto but under-reserved medical malpractice by about 50-60%). The ML methods have no reserve
range yet; use Mack for uncertainty. Gradient boosting is less reliable on the incurred basis.

## Reinsurance & Financial Analytics

**What it answers:** financial performance, whether booked reserves were adequate, how much business is
reinsured, and how results react to reinsurance and reserve changes.

**How to read it**
- *Financial performance*: ultimate loss ratios by accident year (as booked, chain ladder, hindsight) and
  prior-year development: above zero means reserves were strengthened (adverse), below zero released (favourable).
- *Reserve adequacy*: each reserve as a share of what was needed in hindsight (100% = exactly right).
- *Reinsurance*: ceded premium and cession rates. Losses in the data are net only, so reinsurance is
  measured on premium.
- *Scenario analysis*: illustrative calculators (quota share and reserve sensitivity). They use example
  figures, not the CAS data.

**Watch out for:** "hindsight" uses the companies' own estimate at development year 10, which is still an estimate.

## Year-end Reserve Close Pack

**What it answers:** how booked reserves moved over the year, whether claims developed as expected, and
what needs attention before sign-off. It uses only data known at the close date.

**How to read it**
- *Reserve roll-forward*: opening reserve - payments on earlier years + prior-year development + reserve for
  the new accident year = closing reserve.
- *Actual vs expected (A/E)*: above 1 means more claims development than last year's model expected.
- *Model vs booked*: booked reserve compared with the three methods. Booked below all three is flagged.
- *Exceptions*: automatic flags, high severity first. Filter by severity, level or rule.
- *Unusual patterns (ML)*: companies whose movements in the year, taken together, are unusual for their line
  (rule ANOMALY). The table lists the drivers in plain words. In the heatmap, orange means above the line's
  typical company and blue means below. The *hindsight check* shows whether flagged companies' reserves later
  turned out worse than those of other companies.
- *AI commentary*: a draft narrative written by Claude. Every number in it is inserted from the close
  figures, not typed by the AI. It stays a **draft** until a named reviewer ticks the confirmation and
  approves it. Read it against the tables before approving.

**Watch out for:** the commentary may suggest possible drivers of a movement; these are prompts to
investigate, not conclusions. An anomaly flag means "unusual, take a look", not "wrong". Many are explained by
mergers, run-off books or changes in reinsurance.

## Ask the Data

**What it answers:** quick factual questions about the data in plain English, for example "What was the
2007 chain ladder paid reserve for commercial auto?"

**How to read it**
- The answer comes first. A green note means every figure matched the query result; an amber note lists
  figures to check.
- **How this was answered** shows the SQL query and the result table, so you can verify the answer or
  reuse the query.
- Follow-up questions work ("and for incurred?"). Use the thumbs to rate answers; this improves the tool.

**Watch out for:** the assistant only reads the data (it cannot change anything) and declines questions the
data cannot answer, such as forecasts or other companies' results. For figures going into an official
report, check the table under **How this was answered**.

## Glossary

| Term | Meaning |
|---|---|
| Accident year | Year in which the claims happened |
| Development year / lag | Years since the start of the accident year (1 = same year) |
| Paid / incurred | Claims paid so far / paid plus case reserves (incurred here excludes IBNR) |
| Booked reserve | The company's own reserve as filed: case reserves plus IBNR |
| IBNR / reserve | Amount still to be paid on claims already incurred |
| Ultimate | Estimated final cost of an accident year = paid to date + reserve |
| Loss ratio | Losses / earned premium |
| Prior-year development (PYD) | Change in the estimate for earlier accident years; positive = adverse |
| Chain ladder | Projects losses using past growth factors |
| Bornhuetter-Ferguson (BF) | Blends an expected loss ratio with emerging losses; stable for recent years |
| Cape Cod | Like BF, but estimates the expected loss ratio from the data |
| Mack | Chain ladder plus a statistical estimate of its uncertainty |
| Gradient boosting (ML) | Machine learning model of claims development trained on all companies together |
| Learned blend (ML) | Weighted average of the methods, with weights learned from their past accuracy |
| DeepTriangle | Neural network that predicts each accident year's future development from its past |
| A/E | Actual / expected development |
| Cession rate | Share of premium passed to reinsurers |
| Anomaly (ML) | A company whose combination of movements in the year is rare for its line |

## Limitations

- Public, anonymised regulatory data for 1998-2007; not any company's internal data.
- Losses are net of reinsurance; there are no expense or gross loss figures (no combined ratio from data).
- Models have no tail factor beyond development year 10.
- AI features (close commentary, Ask the Data) need an Anthropic API key; everything else works without one.

## Feedback and help

Use **Give feedback** in the sidebar of any page: it goes straight to the platform team
(`reports/output/feedback.jsonl`). Changes are listed in **What's new** on the Reserve Overview page.
