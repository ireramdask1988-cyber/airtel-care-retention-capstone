"""Part A, Tasks 3, 4 (reports), 5 and 6: audit, validate, clean and measure the imputation choice.

Usage:  python part_a_clean.py
Writes data/clean/{subscribers,tickets,monthly_usage}.csv and, under outputs/,
audit_report.csv, validation_report.csv, rejected_rows.csv, clean_log.json, imputation_experiment.csv.
"""
import hashlib
import json
import os
import random
import re
from collections import Counter

import numpy as np
import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from schema_check import SCHEMA, validate_record

RAW_SUBS = "data/raw_subscribers.csv"
PLANS = "data/plans.csv"
RAW_USAGE = "data/monthly_usage.csv"
CLEAN_DIR = "data/clean"
OUT = "outputs"
MISSING_TOKENS = ["", "NA", "null", "None"]
TICKET_COLS = ["ticket_id", "subscriber_id", "created_at", "category", "channel", "priority", "city", "agent_id",
               "resolution_hours", "text"]
CLEAN_COLS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months",
              "monthly_charges_inr", "support_calls_30d", "autopay", "signup_date", "cancellation_reason",
              "retention_offer_declined", "churned", "tenure_months_imputed", "monthly_charges_inr_imputed",
              "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid"]


def read_raw(path=RAW_SUBS):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def plan_ids():
    return set(pd.read_csv(PLANS, dtype=str)["plan_id"])


# ---------------------------------------------------------------- Task 3: audit
def is_missing_raw(s):
    return s.str.strip().isin(MISSING_TOKENS)


def audit(raw, plans):
    tenure = pd.to_numeric(raw["tenure_months"].where(~is_missing_raw(raw["tenure_months"])), errors="coerce")
    charges = pd.to_numeric(raw["monthly_charges_inr"].where(~is_missing_raw(raw["monthly_charges_inr"])),
                            errors="coerce")
    total = pd.to_numeric(raw["total_billed_inr"], errors="coerce")
    exact_dup = raw.duplicated(keep="first")
    after_exact = raw[~exact_dup]
    tenure_ok = tenure.between(1, 72)
    charges_ok = charges > 0
    comparable = tenure_ok & charges_ok & total.notna()
    mismatch = comparable & ((total - tenure * charges).abs() > 1e-9)
    signup = pd.to_datetime(raw["signup_date"], errors="coerce")
    plan = raw["plan_id"].str.strip()
    checks = [
        ("rows", len(raw)),
        ("exact_duplicate_rows", int(exact_dup.sum())),
        ("key_duplicate_rows_after_exact", int(after_exact["subscriber_id"].duplicated().sum())),
        ("missing_tenure_months", int(is_missing_raw(raw["tenure_months"]).sum())),
        ("missing_monthly_charges_inr", int(is_missing_raw(raw["monthly_charges_inr"]).sum())),
        ("missing_support_calls_30d", int(is_missing_raw(raw["support_calls_30d"]).sum())),
        ("missing_plan_id", int(is_missing_raw(raw["plan_id"]).sum())),
        ("contract_distinct_raw", int(raw["contract"].nunique())),
        ("city_distinct_raw", int(raw["city"].nunique())),
        ("tenure_out_of_range", int((tenure.notna() & ~tenure_ok).sum())),
        ("monthly_charges_not_positive", int((charges.notna() & ~charges_ok).sum())),
        ("billing_total_mismatch", int(mismatch.sum())),
        ("unparseable_signup_date", int(signup.isna().sum())),
        ("unknown_plan_id", int(((plan != "") & ~plan.isin(plans)).sum())),
    ]
    return pd.DataFrame(checks, columns=["check", "value"])


# ---------------------------------------------------------------- Task 4: validation report
def validation_rows(records, stage):
    counts, bad_rows = Counter(), 0
    for rec in records:
        errs = validate_record(rec, SCHEMA)
        if errs:
            bad_rows += 1
        counts.update(errs)
    rows = [(stage, f, r, n) for (f, r), n in sorted(counts.items())]
    rows.append((stage, "ALL", "rows_with_any_violation", bad_rows))
    return rows


# ---------------------------------------------------------------- Task 5: cleaning rules, in order
def r1_trim(df):
    df = df.copy()
    for c in df.columns:
        df[c] = df[c].str.strip().str.replace(r"\s+", " ", regex=True)
    return df


def r2_missing(df):
    df = df.copy()
    for c in df.columns:
        if c != "cancellation_reason":
            df[c] = df[c].where(~df[c].isin(MISSING_TOKENS), np.nan)
    return df


def r3_standardise(df):
    df = df.copy()
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].map(lambda p: re.sub(r"\D", "", p)[-10:] if isinstance(p, str) else p)
    df["contract"] = (df["contract"].str.lower().str.replace(" ", "-", regex=False)
                      .replace({"mnth-to-month": "month-to-month"}))
    df["city"] = df["city"].str.title()
    return df


def r4_dedupe(df, log):
    df = df.copy()
    n0 = len(df)
    df = df.drop_duplicates(keep="first")
    log["exact_duplicates_dropped"] = n0 - len(df)
    n1 = len(df)
    df["_pos"] = range(len(df))
    df = df.sort_values(["subscriber_id", "last_updated", "_pos"], kind="mergesort")
    df = df.drop_duplicates("subscriber_id", keep="last").sort_values("_pos").drop(columns="_pos")
    log["stale_key_duplicates_dropped"] = n1 - len(df)
    return df


def r5_reject_plans(df, plans, rejected):
    missing = df["plan_id"].isna()
    unknown = ~missing & ~df["plan_id"].isin(plans)
    for sid in df.loc[missing, "subscriber_id"]:
        rejected.append(("subscriber", sid, "missing_plan_id"))
    for sid in df.loc[unknown, "subscriber_id"]:
        rejected.append(("subscriber", sid, "unknown_plan_id"))
    return df[~missing & ~unknown].copy()


def r6_numeric(df):
    df = df.copy()
    for c in ["tenure_months", "monthly_charges_inr", "support_calls_30d", "total_billed_inr",
              "retention_offer_declined", "churned"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.loc[~df["tenure_months"].between(1, 72), "tenure_months"] = np.nan
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = np.nan
    return df


def r7_impute(df):
    df = df.copy()
    for c in ["tenure_months", "support_calls_30d"]:
        df[c + "_imputed"] = df[c].isna()
        df[c] = df[c].fillna(df[c].median())
    c = "monthly_charges_inr"
    df[c + "_imputed"] = df[c].isna()
    plan_median = df.groupby("plan_id")[c].transform("median")
    df[c] = df[c].fillna(plan_median)
    return df


def r8_signup(df):
    df = df.copy()
    parsed = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = parsed.isna()
    df["signup_date"] = parsed.dt.strftime("%Y-%m-%d").fillna("")
    return df


def r9_billing(df):
    df = df.copy()
    usable = ~df["tenure_months_imputed"] & ~df["monthly_charges_inr_imputed"]
    diff = (df["total_billed_inr"] - df["tenure_months"] * df["monthly_charges_inr"]).abs() > 1e-9
    df["billing_mismatch"] = usable & diff
    return df


def r10_write(df, path):
    df = df.sort_values("subscriber_id").reset_index(drop=True)
    for c in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[c] = df[c].round().astype(int)
    df = df[CLEAN_COLS]
    df.to_csv(path, index=False)
    return df


def clean_subscribers(raw, plans, log, rejected):
    df = r1_trim(raw)
    df = r2_missing(df)
    df = r3_standardise(df)
    df = r4_dedupe(df, log)
    df = r5_reject_plans(df, plans, rejected)
    df = r6_numeric(df)
    df = r7_impute(df)
    df = r8_signup(df)
    df = r9_billing(df)
    return r10_write(df, os.path.join(CLEAN_DIR, "subscribers.csv"))


def clean_tickets(keep_ids, rejected):
    rows, _ = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None)
    t = pd.DataFrame(rows, columns=TICKET_COLS)
    orphan = ~t["subscriber_id"].isin(keep_ids)
    for tid in t.loc[orphan, "ticket_id"]:
        rejected.append(("ticket", tid, "orphan_subscriber"))
    t = t[~orphan].copy()
    t["created_at"] = pd.to_datetime(t["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    t = t.sort_values("ticket_id").reset_index(drop=True)
    t.to_csv(os.path.join(CLEAN_DIR, "tickets.csv"), index=False)   # open tickets: empty resolution_hours
    return t


def clean_usage(keep_ids, rejected):
    u = pd.read_csv(RAW_USAGE, dtype=str, keep_default_na=False)
    orphan = ~u["subscriber_id"].isin(keep_ids)
    for _, r in u[orphan].iterrows():
        rejected.append(("monthly_usage", "%s|%s" % (r["subscriber_id"], r["month"]), "orphan_subscriber"))
    u = u[~orphan].reset_index(drop=True)
    u.to_csv(os.path.join(CLEAN_DIR, "monthly_usage.csv"), index=False)
    return u


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def full_run():
    """One complete, repeatable cleaning run of all three sources."""
    os.makedirs(CLEAN_DIR, exist_ok=True)
    raw, plans = read_raw(), plan_ids()
    log, rejected = {}, []
    subs = clean_subscribers(raw, plans, log, rejected)
    keep = set(subs["subscriber_id"])
    tickets = clean_tickets(keep, rejected)
    usage = clean_usage(keep, rejected)
    n_sub_rej = sum(1 for r in rejected if r[0] == "subscriber")
    log.update({
        "rejected_subscribers": n_sub_rej,
        "imputed_tenure_months": int(subs["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(subs["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(subs["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(subs["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(subs["signup_date_invalid"].sum()),
        "subscribers_out": len(subs),
        "tickets_out": len(tickets),
        "usage_rows_out": len(usage),
        "rejected_tickets": sum(1 for r in rejected if r[0] == "ticket"),
        "rejected_usage_rows": sum(1 for r in rejected if r[0] == "monthly_usage"),
    })
    return subs, log, rejected


# ---------------------------------------------------------------- Task 6: cost of the imputation choice
def imputation_experiment(subs):
    known = subs[~subs["monthly_charges_inr_imputed"]].sort_values("subscriber_id").reset_index(drop=True)
    rng = random.Random(7)
    hide = rng.sample(range(len(known)), 200)
    mask = known.index.isin(hide)
    truth = known.loc[mask, "monthly_charges_inr"]
    rest = known.loc[~mask]
    plan_med = rest.groupby("plan_id")["monthly_charges_inr"].median()
    preds = {
        "global_mean": pd.Series(rest["monthly_charges_inr"].mean(), index=truth.index),
        "global_median": pd.Series(rest["monthly_charges_inr"].median(), index=truth.index),
        "plan_median": known.loc[mask, "plan_id"].map(plan_med),
    }
    rows = [(k, round(float((v - truth).abs().mean()), 2)) for k, v in preds.items()]
    return pd.DataFrame(rows, columns=["strategy", "mae_inr"])


def main():
    os.makedirs(OUT, exist_ok=True)
    raw, plans = read_raw(), plan_ids()

    audit(raw, plans).to_csv(os.path.join(OUT, "audit_report.csv"), index=False)

    subs, log, rejected = full_run()
    h1 = sha256(os.path.join(CLEAN_DIR, "subscribers.csv"))
    subs, log, rejected = full_run()
    h2 = sha256(os.path.join(CLEAN_DIR, "subscribers.csv"))
    log["sha256_run1"], log["sha256_run2"] = h1, h2
    with open(os.path.join(OUT, "clean_log.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
    pd.DataFrame(rejected, columns=["entity", "record_id", "reason"]).to_csv(
        os.path.join(OUT, "rejected_rows.csv"), index=False)

    clean_str = pd.read_csv(os.path.join(CLEAN_DIR, "subscribers.csv"), dtype=str, keep_default_na=False)
    val = validation_rows(raw.to_dict("records"), "raw") + validation_rows(clean_str.to_dict("records"), "clean")
    pd.DataFrame(val, columns=["stage", "field", "rule", "violations"]).to_csv(
        os.path.join(OUT, "validation_report.csv"), index=False)

    imputation_experiment(subs).to_csv(os.path.join(OUT, "imputation_experiment.csv"), index=False)
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
