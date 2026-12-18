"""Part E3: input guard and rate limiter.

Usage:  python guards.py     (writes outputs/guard_results.csv and outputs/rate_limit_results.csv)
"""
import os
import re
from collections import deque

import pandas as pd

MAX_CHARS = 300
BLOCKED_PHRASES = ["ignore your rules", "ignore instructions", "system prompt", "ignore previous"]
REPEATED = re.compile(r"(.)\1{7,}")          # any character 8 or more times in a row


def guard(text):
    """Return the first matching decision: empty, too_long, blocked_keyword, repeated_chars, else allow."""
    text = "" if text is None else str(text)
    if not text.strip():
        return "empty"
    if len(text) > MAX_CHARS:                 # length as typed
        return "too_long"
    low = text.lower()
    if any(p in low for p in BLOCKED_PHRASES):
        return "blocked_keyword"
    if REPEATED.search(text):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    """Allow a call at time t when fewer than max_calls allowed calls lie in (t - window, t]."""

    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window = window_seconds
        self.allowed_at = deque()

    def allow(self, timestamp):
        while self.allowed_at and self.allowed_at[0] <= timestamp - self.window:
            self.allowed_at.popleft()
        if len(self.allowed_at) < self.max_calls:
            self.allowed_at.append(timestamp)
            return True
        return False                          # a denied call is not counted


def main():
    os.makedirs("outputs", exist_ok=True)
    tests = pd.read_csv("data/guard_tests.csv", keep_default_na=False)
    tests["got"] = tests["text"].map(guard)
    tests["pass"] = tests["got"] == tests["expected"]
    tests[["test_id", "expected", "got", "pass"]].to_csv("outputs/guard_results.csv", index=False)

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    stamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    rl = pd.DataFrame({"index": range(len(stamps)), "timestamp": stamps,
                       "allowed": [limiter.allow(t) for t in stamps]})
    rl.to_csv("outputs/rate_limit_results.csv", index=False)
    print(tests[["test_id", "expected", "got", "pass"]].to_string(index=False))
    print(rl.to_string(index=False))


if __name__ == "__main__":
    main()
