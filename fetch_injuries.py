"""Fetch the latest official NBA injury report and save it as JSON. Best effort: never raises.

Runs in its OWN virtual environment, because the nbainjuries package needs Java and pandas<3:

    python3 -m venv .venv-injuries
    .venv-injuries/bin/pip install -r requirements-injuries.txt
    .venv-injuries/bin/python fetch_injuries.py

Writes data/injuries.json (what the page shows) and appends one line per run to
data/injury_history.jsonl (a record of what was known when, for judging a future injury-aware model).
If anything fails it prints a warning and leaves the previous files alone.
"""
import argparse
import json
import os
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from injury_norm import normalize  # noqa: E402


def find_latest_report(now, check, max_hours=10):
    """Walk back in 15-minute steps from `now` (naive US/Eastern) to the newest report that exists."""
    base = now.replace(minute=now.minute - now.minute % 15, second=0, microsecond=0)
    for step in range(max_hours * 4 + 1):
        ts = base - timedelta(minutes=15 * step)
        if check(ts):
            return ts
    return None


def write_json_atomic(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)), suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def append_history(path, obj):
    with open(path, "a") as f:
        f.write(json.dumps(obj, separators=(",", ":")) + "\n")


def build_payload(report_ts, rows):
    teams = normalize(rows)
    if not teams:
        raise ValueError("report parsed but no teams were recognised (did the PDF layout change?)")
    return {"report_time_et": report_ts.strftime("%Y-%m-%d %H:%M"),
            "fetched_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "teams": teams}


def main(out, history):
    try:
        from nbainjuries import injury
        now = datetime.now(ZoneInfo("America/New_York")).replace(tzinfo=None)
        ts = find_latest_report(now, injury.check_reportvalid)
        if ts is None:
            print("warning: no injury report found in the last 10 hours; leaving injuries.json unchanged")
            return 0
        df = injury.get_reportdata(ts, return_df=True)
        payload = build_payload(ts, df.to_dict("records"))
        write_json_atomic(out, payload)
        append_history(history, payload)
        n = sum(len(t["players"]) for t in payload["teams"])
        days = sorted({t["date"] for t in payload["teams"]})
        print(f"injury report {payload['report_time_et']} ET: {len(payload['teams'])} team entries "
              f"across {len(days)} game day(s) ({', '.join(days)}), {n} players listed")
    except Exception as e:                                   # a missing report must never break the daily job
        print(f"warning: injury report unavailable ({type(e).__name__}: {e}); leaving files unchanged")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/injuries.json")
    ap.add_argument("--history", default="data/injury_history.jsonl")
    a = ap.parse_args()
    sys.exit(main(a.out, a.history))
