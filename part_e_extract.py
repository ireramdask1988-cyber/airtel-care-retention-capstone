"""Part E1, Tasks 2-3: extraction with retries and feedback, measured on the first 300 clean tickets.

Usage:  python part_e_extract.py
Writes outputs/extraction_tradeoff.csv, extraction_results.csv (max_attempts=2), prompt_cleaning.json,
extraction_quality.json.
"""
import json
import os

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

OUT = "outputs"
CATEGORY_TO_ISSUE = {"billing": "billing", "router": "technical", "roaming": "technical", "sim": "technical",
                     "cancellation": "cancellation", "other": "other"}


def extract(ticket_id, text, max_attempts):
    """Return a dict with status, attempts, failure_reason, result, prompt_chars."""
    feedback, chars, reason = "", 0, ""
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError as exc:
            reason = "parse"
            feedback = "Your previous response was invalid: %s. Reply with one JSON object only, no code fence." % exc
            continue
        problems = check(result)
        if problems:
            reason = "validation"
            feedback = "Your previous response was invalid: %s." % "; ".join(problems)
            continue
        return {"status": "accepted", "attempts": attempt, "failure_reason": "", "result": result,
                "prompt_chars": chars}
    return {"status": "rejected", "attempts": max_attempts, "failure_reason": reason, "result": None,
            "prompt_chars": chars}


def load_sample(n=300):
    t = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(n).reset_index(drop=True)
    return t


def run(sample, max_attempts):
    rows = []
    for r in sample.itertuples(index=False):
        out = extract(r.ticket_id, clean_for_prompt(r.text), max_attempts)
        res = out["result"] or {}
        rows.append({"ticket_id": r.ticket_id, "status": out["status"], "attempts": out["attempts"],
                     "failure_reason": out["failure_reason"], "issue_type": res.get("issue_type", ""),
                     "urgency": res.get("urgency", ""), "category": r.category,
                     "prompt_chars": out["prompt_chars"]})
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    sample = load_sample()

    trade = []
    for m in (1, 2, 3):
        res = run(sample, m)
        accepted = int((res["status"] == "accepted").sum())
        trade.append({"max_attempts": m, "accepted": accepted, "rejected": len(res) - accepted,
                      "mean_attempts": round(res["attempts"].sum() / len(res), 4),
                      "prompt_chars": int(res["prompt_chars"].sum())})
        if m == 2:
            res[["ticket_id", "status", "attempts", "failure_reason", "issue_type", "urgency"]].to_csv(
                os.path.join(OUT, "extraction_results.csv"), index=False)
            ok = res[res["status"] == "accepted"]
            agree = (ok["issue_type"] == ok["category"].map(CATEGORY_TO_ISSUE)).mean()
            with open(os.path.join(OUT, "extraction_quality.json"), "w", encoding="utf-8") as f:
                json.dump({"accepted": len(ok), "issue_type_agreement": round(float(agree), 4)}, f, indent=2)
    pd.DataFrame(trade).to_csv(os.path.join(OUT, "extraction_tradeoff.csv"), index=False)

    before = int(sample["text"].str.len().sum())
    after = int(sample["text"].map(clean_for_prompt).str.len().sum())
    with open(os.path.join(OUT, "prompt_cleaning.json"), "w", encoding="utf-8") as f:
        json.dump({"chars_before": before, "chars_after": after,
                   "reduction_pct": round(100 * (before - after) / before, 2)}, f, indent=2)

    for name in ["extraction_tradeoff.csv", "extraction_quality.json", "prompt_cleaning.json"]:
        print("==", name)
        print(open(os.path.join(OUT, name), encoding="utf-8").read())


if __name__ == "__main__":
    main()
