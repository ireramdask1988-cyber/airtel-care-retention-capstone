"""Part B, Tasks 1-2: build data/care.db from Part A's clean files and prove the constraints work.

Usage:  python build_db.py
Writes outputs/db_counts.csv and outputs/constraint_tests.csv.
"""
import os
import sqlite3

import pandas as pd

DB = "data/care.db"
TABLES = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]
SUB_COLS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months", "monthly_charges_inr",
            "support_calls_30d", "autopay", "signup_date", "cancellation_reason", "retention_offer_declined",
            "churned"]


def connect(path=DB):
    con = sqlite3.connect(path)
    con.execute("PRAGMA foreign_keys = ON")      # on every connection, or foreign keys are not enforced
    return con


def none_if_empty(v):
    return None if pd.isna(v) or v == "" else v


def load(con):
    plans = pd.read_csv("data/plans.csv")
    agents = pd.read_csv("data/agents.csv")
    subs = pd.read_csv("data/clean/subscribers.csv", dtype={"phone": str}, keep_default_na=False)
    tickets = pd.read_csv("data/clean/tickets.csv", keep_default_na=False)
    usage = pd.read_csv("data/clean/monthly_usage.csv")

    subs = subs[SUB_COLS].copy()                 # bookkeeping columns (*_imputed, flags) stay out of the database
    subs["autopay"] = (subs["autopay"] == "Yes").astype(int)
    for c in ["signup_date", "cancellation_reason"]:
        subs[c] = subs[c].map(none_if_empty)
    tickets["resolution_hours"] = tickets["resolution_hours"].map(none_if_empty)

    def insert(table, df):
        cols = list(df.columns)
        sql = "INSERT INTO %s (%s) VALUES (%s)" % (table, ", ".join(cols), ", ".join("?" * len(cols)))
        rows = [tuple(None if pd.isna(v) else (v.item() if hasattr(v, "item") else v) for v in r)
                for r in df.itertuples(index=False)]
        con.executemany(sql, rows)

    insert("plans", plans)
    insert("agents", agents)
    insert("subscribers", subs)
    insert("tickets", tickets)
    insert("monthly_usage", usage)
    con.commit()


def counts(con):
    return pd.DataFrame([(t, con.execute("SELECT COUNT(*) FROM %s" % t).fetchone()[0]) for t in TABLES],
                        columns=["table", "rows"])


def constraint_tests(con):
    s1 = con.execute("SELECT * FROM subscribers WHERE subscriber_id = 'S0001'").fetchone()
    phone_taken = s1[2]
    base = dict(zip([d[0] for d in con.execute("SELECT * FROM subscribers LIMIT 0").description], s1))
    base.pop("country")

    def sub_insert(**changes):
        rec = dict(base, **changes)
        cols = list(rec)
        con.execute("INSERT INTO subscribers (%s) VALUES (%s)" % (", ".join(cols), ", ".join("?" * len(cols))),
                    [rec[c] for c in cols])

    tests = [
        ("fk_unknown_plan", lambda: sub_insert(subscriber_id="S9001", phone="9000000001", plan_id="P99")),
        ("pk_duplicate", lambda: sub_insert(phone="9000000002")),                       # second S0001
        ("unique_phone", lambda: sub_insert(subscriber_id="S9003", phone=phone_taken)),
        ("not_null_name", lambda: sub_insert(subscriber_id="S9004", phone="9000000004", name=None)),
        ("fk_unknown_subscriber", lambda: con.execute(
            "INSERT INTO tickets (ticket_id, subscriber_id, created_at, category, channel, priority, city, agent_id,"
            " resolution_hours, text) VALUES ('T9999', 'S9999', '2026-10-01T10:00:00', 'billing', 'app', 'Low',"
            " 'Delhi', 'A01', NULL, 'test')")),
    ]
    out = []
    for name, action in tests:
        try:
            action()
            out.append((name, False, "no error raised"))
        except sqlite3.IntegrityError as exc:
            out.append((name, True, str(exc)))
        finally:
            con.rollback()

    # defaults: insert without country or support_calls_30d, read them back, roll back
    con.execute("INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months,"
                " monthly_charges_inr, autopay, retention_offer_declined, churned)"
                " VALUES ('S9006', 'Test Default', '9000000006', 'Delhi', 'P01', 'one-year', 12, 299, 0, 0, 0)")
    country, calls = con.execute(
        "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9006'").fetchone()
    con.rollback()
    out.append(("defaults", False, "country=%s;support_calls_30d=%s" % (country, calls)))
    return pd.DataFrame(out, columns=["test", "raised", "message"])


def main():
    os.makedirs("outputs", exist_ok=True)
    if os.path.exists(DB):
        os.remove(DB)                            # rebuild from scratch so every run is identical
    con = connect()
    with open("schema.sql", encoding="utf-8") as f:
        con.executescript(f.read())
    con.execute("PRAGMA foreign_keys = ON")      # executescript leaves it on, but state it again after the DDL
    load(con)

    tests = constraint_tests(con)
    tests.to_csv("outputs/constraint_tests.csv", index=False)
    c = counts(con)                              # counted after the rolled-back tests: unchanged
    c.to_csv("outputs/db_counts.csv", index=False)
    con.close()
    print(c.to_string(index=False))
    print(tests.to_string(index=False))


if __name__ == "__main__":
    main()
