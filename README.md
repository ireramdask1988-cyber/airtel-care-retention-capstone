# Airtel Care and Retention Desk — Capstone

Build and evaluate a churn model and a grounded care assistant, on synthetic Airtel-style data
(subscribers, six months of usage, three months of support tickets, all ending 31 October 2026).
Everything runs offline from files in this repository. Every number below is read from a file under
`outputs/` that committed code writes.

## How to run

Python 3.12 or newer (developed on Python 3.13.12). From the repository root:

```
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python generate_data.py           # prints 2450 3582 8 30 16 40 14
python part_a_ingest.py           # outputs/ingest_report.json
python part_a_clean.py            # data/clean/*.csv and the Part A reports in outputs/

python build_db.py                # data/care.db, outputs/db_counts.csv, outputs/constraint_tests.csv
python run_queries.py             # outputs/sql_q01_filter.csv ... outputs/sql_q09_features.csv
python part_b_reconcile.py        # reconciliation, engine timings, outputs/subscriber_features.csv
```

<!-- Parts C to E: commands are added here as each part is finished. -->

No key is needed. `part_a_ingest.py` reads `CARE_API_TOKEN` from the environment and falls back to the public
`demo-key` of the offline stand-in; a `.env` file, if you create one, is ignored by git.

## Repository layout

| Path | What it is |
|---|---|
| `generate_data.py`, `mock_api.py`, `mock_llm.py`, `run_queries.py` | Provided files, committed verbatim |
| `data/` | The eight generated files; `data/clean/` holds Part A's clean outputs |
| `part_a_ingest.py` | Paginated, rate-limited ticket ingestion (`fetch_all`) |
| `schema_check.py` | The schema and `validate_record` (never normalises) |
| `part_a_clean.py` | Audit, validation report, the ten cleaning rules, imputation experiment |
| `schema.sql`, `build_db.py` | Five constrained SQLite tables, the load, and the constraint tests |
| `queries.sql` | The nine named queries q01–q09 (run by `run_queries.py`) |
| `part_b_reconcile.py` | SQLite answers recomputed in pandas and DuckDB; engine timings |
| `outputs/` | Every measured report |

## Part A — Ingest, validate and clean

**A-1. Audit findings that would distort a churn model.**
First, `contract` arrives in 13 distinct raw spellings for only three real values (`contract_distinct_raw` = 13 in
`outputs/audit_report.csv`); contract type is one of the strongest churn drivers, and one-hot encoding the raw
strings would split its signal across ten meaningless categories. Second, the export repeats subscribers:
30 exact duplicate rows and a further 20 stale duplicates of a key (`exact_duplicate_rows`,
`key_duplicate_rows_after_exact`), which double-weight those people and can put the same subscriber in both the
training and test sets, inflating every test score. Third, tenure is unreliable for 96 rows: 90 are missing and 6
are impossible values such as 999 or -4 (`missing_tenure_months`, `tenure_out_of_range`); tenure strongly
lowers churn risk, so leaving these in would either drop rows or let a few absurd values dominate the coefficient.

**A-2. Trade-off: imputing `monthly_charges_inr`.**
On 200 hidden charges (`outputs/imputation_experiment.csv`), the median within `plan_id` misses by INR 50.25 on
average, against INR 187.15 for the overall median and INR 194.38 for the overall mean. I used the plan median;
choosing the overall median instead would have cost about INR 137 of error per imputed subscriber (187.15 − 50.25),
because charges are set mostly by the plan price. The overall median would be the better choice when the plan is
unknown or unreliable, or when a plan has so few subscribers that its own median is unstable (for example a plan
launched last month).

## Part B — Relational layer and SQL answers

**B-1. Trade-off: engine choice, and UNION versus UNION ALL.**
In my run (`outputs/engine_comparison.csv`) q07 took 0.0088 s in SQLite, 0.0065 s in pandas and 0.0072 s in DuckDB,
and q08 took 0.0322 s, 0.0539 s and 0.0106 s. These tables are tiny (2,388 subscribers, 14,328 usage rows), so the
gaps are milliseconds and partly noise; they cannot be extrapolated linearly. For a nightly job on 100 million rows I
would still use DuckDB: it is already the fastest on q08, the window-function query that does the most work, and its
columnar, multi-threaded engine is built for large scans and window functions, while SQLite runs single-threaded
row by row and pandas must hold the whole table in memory. Every engine returned the same answers
(`outputs/sql_pandas_reconciliation.csv`, all six rows match), so the choice is about speed and memory, not
correctness. In q05 (`outputs/sql_q05_set_operations.csv`) UNION ALL counts 1,501 subscriber rows and UNION
counts 1,261: the 240 subscribers with both a billing and a router ticket are counted twice by UNION ALL. UNION is
right when the question is "how many different people", as here; UNION ALL is right when every row is a separate
event to keep (for example stacking two months of tickets), and it is also cheaper because it skips the
de-duplication step.

**B-2. What each constraint prevented** (`outputs/constraint_tests.csv`).
- `fk_unknown_plan`: a subscriber on plan P99, which does not exist; without it, joins to `plans` would silently drop
  that subscriber and the plan's price and line would be unknown in the feature table.
- `pk_duplicate`: a second S0001; without it, the subscriber would be counted twice in every total, appear twice in
  the model data and could sit in both the training and the test split.
- `unique_phone`: two subscribers sharing one phone number; without it, outreach calls and SMS porting codes could
  go to the wrong customer.
- `not_null_name`: a subscriber with no name; without it, care agents and the assistant would address a customer
  with a blank, and the record could not be checked against identity documents.
- `fk_unknown_subscriber`: a ticket for S9999, who does not exist; without it, ticket counts per subscriber would
  include orphan tickets that no subscriber's features can use, and city-level service statistics would be inflated.

<!-- Parts C to E, the trade-off ledger and the decision memo are added as each part is finished. -->
