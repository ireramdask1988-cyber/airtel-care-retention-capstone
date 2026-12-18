"""Part E5: two priority queues of 25 tickets, urgency only against risk aware.

Usage:  python part_e_queue.py     (after part_e_extract.py and part_d_model.py)
Writes outputs/priority_queue.csv (risk-aware order) and outputs/queue_evaluation.json.
"""
import json
import os

import pandas as pd

QUEUE_SIZE = 25
URGENCY_ORDER = {"urgent": 0, "normal": 1, "low": 2}
BAND_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def load():
    ext = pd.read_csv("outputs/extraction_results.csv")
    ext = ext[ext["status"] == "accepted"]                               # the 293 accepted extractions
    tickets = pd.read_csv("data/clean/tickets.csv")[["ticket_id", "subscriber_id", "created_at"]]
    scores = pd.read_csv("outputs/churn_scores.csv")
    df = ext.merge(tickets, on="ticket_id", how="left").merge(scores, on="subscriber_id", how="left")
    df["urgency_rank"] = df["urgency"].map(URGENCY_ORDER)
    df["band_rank"] = df["risk_band"].map(BAND_ORDER)
    return df


def churn_rate(queue, churned):
    subs = queue["subscriber_id"].unique()
    return len(subs), float(churned.loc[subs].mean())


def main():
    os.makedirs("outputs", exist_ok=True)
    df = load()
    features = pd.read_csv("outputs/subscriber_features.csv")
    churned = features.set_index("subscriber_id")["churned"]

    urgency_only = df.sort_values(["urgency_rank", "created_at", "ticket_id"]).head(QUEUE_SIZE)
    risk_aware = df.sort_values(["urgency_rank", "band_rank", "created_at", "ticket_id"]).head(QUEUE_SIZE)

    risk_aware[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]].to_csv(
        "outputs/priority_queue.csv", index=False)

    base = float(churned.mean())
    n_u, rate_u = churn_rate(urgency_only, churned)
    n_r, rate_r = churn_rate(risk_aware, churned)
    evaluation = {"base_churn_rate": round(base, 4),
                  "urgency_only_distinct_subscribers": n_u, "urgency_only_churn_rate": round(rate_u, 4),
                  "risk_aware_distinct_subscribers": n_r, "risk_aware_churn_rate": round(rate_r, 4),
                  "risk_aware_lift": round(rate_r / base, 2),
                  "urgency_only_low_band_tickets": int((urgency_only["risk_band"] == "Low").sum())}
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(evaluation, f, indent=2)
    print(json.dumps(evaluation, indent=2))
    print(risk_aware[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band",
                      "churn_probability"]].head(5).to_string(index=False))


if __name__ == "__main__":
    main()
