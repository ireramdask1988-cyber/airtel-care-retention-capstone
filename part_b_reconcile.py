"""Part B, Task 4: recompute SQL answers in pandas and DuckDB, and time the engines.

Rounding note: SQLite's ROUND rounds a half away from zero, while pandas rounds a half to the even digit,
so the two engines can differ by exactly 0.01 on an exact half (q08, S1861: SQLite -15.63, pandas -15.62).
Every decimal is therefore compared with abs(a - b) <= 0.01 + 1e-9; a literal 0.01 fails on that row
because abs(-15.63 - -15.62) is 0.010000000000001563 in floating point.

Usage:  python part_b_reconcile.py     (after build_db.py and run_queries.py)
Writes outputs/sql_pandas_reconciliation.csv, outputs/q01_unpaged_rows.txt, outputs/engine_comparison.csv
and copies the q09 feature table to outputs/subscriber_features.csv.
"""
import re
import shutil
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd

TOL = 0.01 + 1e-9


def connect():
    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")
    return con


def load_queries(path="queries.sql"):
    text = open(path, encoding="utf-8").read()
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return {n: s.strip().rstrip(";") for n, s in zip(parts[1::2], parts[2::2])}


def frames_match(a, b):
    """Same shape, same columns in order; numbers within TOL, everything else equal."""
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return False
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    for c in a.columns:
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xv, yv = x.to_numpy(dtype=float), y.to_numpy(dtype=float)
            both_nan = np.isnan(xv) & np.isnan(yv)
            close = np.isclose(xv, yv, atol=TOL, rtol=0)
            if not (both_nan | close).all():
                return False
        elif not (x.astype(str) == y.astype(str)).all():
            return False
    return True


# ------------------------------------------------------------------ pandas versions
def pd_q02(subs, plans):
    m = subs.merge(plans, on="plan_id", how="inner")
    g = m.groupby("plan_id").agg(subscribers=("subscriber_id", "count"),
                                 avg_charges_inr=("monthly_charges_inr", "mean"),
                                 churned=("churned", "sum")).reset_index()
    g["churn_rate_pct"] = (100.0 * g["churned"] / g["subscribers"]).round(2)
    g["avg_charges_inr"] = g["avg_charges_inr"].round(2)
    return g[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]].sort_values("plan_id")


def pd_q03(subs, plans):
    m = plans.merge(subs[["subscriber_id", "plan_id"]], on="plan_id", how="left")
    g = m.groupby(["plan_id", "plan_name"])["subscriber_id"].count().reset_index(name="subscribers")
    return g.sort_values("plan_id")


def pd_q05(tickets):
    billing = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    router = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{"n_union_all": len(billing) + len(router), "n_union": len(billing | router),
                          "n_intersect": len(billing & router), "n_billing_only": len(billing - router)}])


def pd_q07(subs):
    d = subs[["city", "subscriber_id", "monthly_charges_inr"]].copy()
    d = d.sort_values(["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True])
    d["row_num"] = d.groupby("city").cumcount() + 1
    d["rnk"] = d.groupby("city")["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
    d["dense_rnk"] = d.groupby("city")["monthly_charges_inr"].rank(method="dense", ascending=False).astype(int)
    d["city_avg_charges_inr"] = d.groupby("city")["monthly_charges_inr"].transform("mean").round(2)
    return d[d["row_num"] <= 3].sort_values(["city", "row_num"])


def pd_q08(usage):
    u = usage.sort_values(["subscriber_id", "month"]).copy()
    g = u.groupby("subscriber_id")["data_gb"]
    u["prev_gb"] = g.shift(1)
    u["avg_3m"] = g.rolling(3, min_periods=1).mean().reset_index(level=0, drop=True)
    o = u[u["month"] == "2026-10"].copy()
    o["usage_change_pct"] = (100.0 * (o["data_gb"] - o["prev_gb"]) / o["prev_gb"]).round(2)
    o["usage_3m_avg_gb"] = o["avg_3m"].round(2)
    o = o.rename(columns={"data_gb": "usage_oct_gb", "prev_gb": "usage_sep_gb"})
    return o[["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]] \
        .sort_values("subscriber_id")


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0


def main():
    q = load_queries()
    con = connect()
    sql = {n: pd.read_sql_query(q[n], con) for n in ["q02_plan_summary", "q03_plan_leftjoin",
                                                      "q05_set_operations", "q07_top_per_city",
                                                      "q08_usage_trend"]}
    subs = pd.read_sql_query("SELECT * FROM subscribers", con)
    plans = pd.read_sql_query("SELECT * FROM plans", con)
    tickets = pd.read_sql_query("SELECT * FROM tickets", con)
    usage = pd.read_sql_query("SELECT * FROM monthly_usage", con)

    other = {"q02_plan_summary": pd_q02(subs, plans), "q03_plan_leftjoin": pd_q03(subs, plans),
             "q05_set_operations": pd_q05(tickets), "q07_top_per_city": pd_q07(subs),
             "q08_usage_trend": pd_q08(usage)}
    rows = [(n, "pandas", len(sql[n]), len(other[n]), bool(frames_match(sql[n], other[n]))) for n in other]

    duck = duckdb.connect()
    duck.register("subscribers", subs)
    duck.register("monthly_usage", usage)
    q07_duck = duck.sql(q["q07_top_per_city"]).df()
    rows.append(("q07_top_per_city", "duckdb", len(sql["q07_top_per_city"]), len(q07_duck),
                 bool(frames_match(sql["q07_top_per_city"], q07_duck))))
    pd.DataFrame(rows, columns=["query", "engine", "rows_sql", "rows_other", "match"]).to_csv(
        "outputs/sql_pandas_reconciliation.csv", index=False)

    unpaged = re.sub(r"\s+LIMIT\s+\d+\s+OFFSET\s+\d+\s*$", "", q["q01_filter"], flags=re.I)
    n_unpaged = len(pd.read_sql_query(unpaged, con))
    with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
        f.write("%d\n" % n_unpaged)

    timings = []
    for name, pd_fn in [("q07_top_per_city", lambda: pd_q07(subs)), ("q08_usage_trend", lambda: pd_q08(usage))]:
        timings.append(("sqlite", name, timed(lambda: pd.read_sql_query(q[name], con))[1]))
        timings.append(("pandas", name, timed(pd_fn)[1]))
        timings.append(("duckdb", name, timed(lambda: duck.sql(q[name]).df())[1]))
    pd.DataFrame(timings, columns=["engine", "query", "seconds"]).round({"seconds": 6}).to_csv(
        "outputs/engine_comparison.csv", index=False)

    shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")
    con.close()
    print(pd.read_csv("outputs/sql_pandas_reconciliation.csv").to_string(index=False))
    print("q01 unpaged rows:", n_unpaged)
    print(pd.read_csv("outputs/engine_comparison.csv").to_string(index=False))


if __name__ == "__main__":
    main()
