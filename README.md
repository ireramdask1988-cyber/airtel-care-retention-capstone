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
```

<!-- Parts B to E: commands are added here as each part is finished. -->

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

<!-- Parts B to E, the trade-off ledger and the decision memo are added as each part is finished. -->
