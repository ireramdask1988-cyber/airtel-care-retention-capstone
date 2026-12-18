"""Part A, Task 2: fetch every ticket from the paginated, rate-limited ticket service.

Usage:  python part_a_ingest.py      (writes outputs/ingest_report.json)
"""
import json
import os
import time

import requests

from mock_api import MockTicketAPI

MAX_FAILURES = 5


def auth_headers():
    """Build the Authorization header. The token is never printed or logged."""
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    return {"Authorization": "Bearer " + token}


def new_stats():
    return {"api_calls": 0, "pages_with_data": 0, "rate_limited_429": 0, "timeouts": 0,
            "simulated_wait_seconds": 0.0, "waits": []}


def _wait(seconds, sleep, stats):
    stats["waits"].append(seconds)
    stats["simulated_wait_seconds"] += seconds
    sleep(seconds)


def request_page(api, page, per_page, headers, sleep, stats):
    """Fetch one page and return its JSON list.

    429 -> wait Retry-After (exact key) or 1, 2, 4, ... seconds, then retry the same page.
    Timeout -> wait 1, 2, 4, ... seconds and retry.
    400 / 401 -> RuntimeError at once, no retry.
    After MAX_FAILURES consecutive failures on one page -> RuntimeError.
    """
    failures = 0
    while True:
        stats["api_calls"] += 1
        try:
            resp = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout:
            stats["timeouts"] += 1
            failures += 1
            if failures >= MAX_FAILURES:
                raise RuntimeError("page %d failed %d times in a row (timeout)" % (page, failures))
            _wait(2 ** (failures - 1), sleep, stats)
            continue

        if resp.status_code in (400, 401):
            raise RuntimeError("HTTP %d on page %d; not retried" % (resp.status_code, page))
        if resp.status_code == 429:
            stats["rate_limited_429"] += 1
            failures += 1
            if failures >= MAX_FAILURES:
                raise RuntimeError("page %d failed %d times in a row (429)" % (page, failures))
            retry_after = resp.headers.get("Retry-After")      # exact key: the stand-in returns a plain dict
            wait = float(retry_after) if retry_after is not None else 2 ** (failures - 1)
            _wait(wait, sleep, stats)
            continue
        if not resp.ok:
            raise RuntimeError("HTTP %d on page %d" % (resp.status_code, page))
        return resp.json()


def fetch_all(api, per_page=50, sleep=time.sleep):
    """Return (rows, stats): every ticket, with repeated ticket_id values dropped (first kept)."""
    stats = new_stats()
    headers = auth_headers()
    raw = []
    page = 1
    while True:
        batch = request_page(api, page, per_page, headers, sleep, stats)
        if not batch:                       # the empty page ends the run (and counted as a call)
            break
        stats["pages_with_data"] += 1
        raw.extend(batch)
        page += 1

    seen, rows = set(), []
    for r in raw:
        if r["ticket_id"] not in seen:
            seen.add(r["ticket_id"])
            rows.append(r)
    stats["raw_rows_fetched"] = len(raw)
    stats["unique_tickets"] = len(rows)
    stats["duplicates_removed"] = len(raw) - len(rows)
    return rows, stats


def check_auth_failure():
    """Call a fresh API once without the header, through the same error handling."""
    api = MockTicketAPI()
    stats = new_stats()
    status = None
    try:
        request_page(api, 1, 50, {}, lambda s: None, stats)
    except RuntimeError as exc:
        status = int(str(exc).split()[1])
    return status, api.calls > 1


def write_report(stats, auth_status, auth_retried, path="outputs/ingest_report.json"):
    wait = stats["simulated_wait_seconds"]
    report = {
        "raw_rows_fetched": stats["raw_rows_fetched"],
        "unique_tickets": stats["unique_tickets"],
        "duplicates_removed": stats["duplicates_removed"],
        "api_calls": stats["api_calls"],
        "pages_with_data": stats["pages_with_data"],
        "rate_limited_429": stats["rate_limited_429"],
        "timeouts": stats["timeouts"],
        "simulated_wait_seconds": int(wait) if float(wait).is_integer() else wait,
        "auth_failure_status": auth_status,
        "auth_failure_retried": auth_retried,
    }
    os.makedirs("outputs", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def main():
    rows, stats = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None)
    status, retried = check_auth_failure()
    report = write_report(stats, status, retried)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
