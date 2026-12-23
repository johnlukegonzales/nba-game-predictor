"""Offline tests for the injury pipeline (no network, no Java).

Run:  python tests/test_injuries.py
"""
import json
import os
import sys
import tempfile
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from fetch_injuries import append_history, build_payload, find_latest_report, write_json_atomic  # noqa: E402
from injury_norm import TEAM_NAMES, flip_name, normalize, short_reason, team_abbr  # noqa: E402

NAN = float("nan")


def row(date="", team="", player="", status="", reason=""):
    return {"Game Date": date, "Game Time": "", "Matchup": "", "Team": team,
            "Player Name": player, "Current Status": status, "Reason": reason}


ROWS = [
    row("12/22/2026", "DetroitPistons", "Cunningham, Cade", "Out", "Injury/Illness - Left Knee; Soreness"),
    row(NAN, NAN, "Duren, Jalen", "Out", "Injury/Illness - Right Ankle; Sprain"),
    row("", "", "Thompson, Ausar", "Available", "Injury/Illness - Illness"),
    row("", "", "Smith, Jamal", "Out", "G League - Two-Way"),
    row("", "OklahomaCityThunder", "Porter Jr., Michael", "Questionable", "Injury/Illness - Back; Spasms"),
    row("", "", "Williams, Jalen", "Out", "Rest"),
    row("12/22/2026", "Golden State Warriors", "NOT YET SUBMITTED", "", ""),
    row("12/22/2026", "LAClippers", "Leonard, Kawhi", "Doubtful", "Injury/Illness - Knee; Injury Management"),
    row("12/22/2026", "Nonexistent Team", "Nobody, Some", "Out", "Rest"),
]


def test_names_and_reasons():
    assert flip_name("Porter Jr., Michael") == "Michael Porter Jr."
    assert flip_name("Cunningham, Cade") == "Cade Cunningham" and flip_name("Nene") == "Nene"
    assert short_reason("Injury/Illness - Left Knee; Soreness") == "left knee"
    assert short_reason("Rest") == "rest" and short_reason("Injury/Illness") == "injury/illness"
    assert short_reason("Injury/Illness - Right Knee/ Injury Recovery") == "right knee/ injury recovery"
    # real output from the NBA PDF: a wrapped cell spilled into the neighbouring row
    assert short_reason("Sprain Injury/Illness - Illness Injury/Illness - Right ACL Repair /") == "illness"
    assert short_reason("Injury/Illness - Right ACL Repair / Surgery") == "right acl repair / surgery"


def test_every_team_name_resolves_and_aliases_work():
    assert all(team_abbr(n) == k for k, n in TEAM_NAMES.items())
    assert team_abbr("OklahomaCityThunder") == "OKC" and team_abbr("Philadelphia76ers") == "PHI"
    assert team_abbr("Los Angeles Clippers") == "LAC" and team_abbr("LAClippers") == "LAC"
    assert team_abbr("Mystery FC") is None


def test_normalize_fills_blanks_filters_noise_and_flags_pending():
    out = {(e["date"], e["team"]): e for e in normalize(ROWS)}
    det = out[("2026-12-22", "DET")]
    assert [p["player"] for p in det["players"]] == ["Cade Cunningham", "Jalen Duren"]   # blanks carried forward
    assert det["players"][0] == {"player": "Cade Cunningham", "status": "Out", "reason": "left knee"}
    assert not det["pending"]                                      # 'Available' and G League rows dropped
    okc = out[("2026-12-22", "OKC")]
    assert [(p["player"], p["status"]) for p in okc["players"]] == [("Michael Porter Jr.", "Questionable"), ("Jalen Williams", "Out")]
    assert okc["players"][1]["reason"] == "rest"
    assert out[("2026-12-22", "GSW")]["pending"] and out[("2026-12-22", "GSW")]["players"] == []
    assert out[("2026-12-22", "LAC")]["players"][0]["status"] == "Doubtful"
    assert len(out) == 4                                           # the unknown team was skipped


def test_find_latest_report_walks_back_in_15_minute_steps():
    seen = []

    def check(ts):
        seen.append(ts)
        return ts == datetime(2026, 12, 22, 7, 45)

    assert find_latest_report(datetime(2026, 12, 22, 8, 7, 33), check) == datetime(2026, 12, 22, 7, 45)
    assert seen[0] == datetime(2026, 12, 22, 8, 0) and len(seen) == 2
    assert find_latest_report(datetime(2026, 12, 22, 8, 7), lambda ts: False, max_hours=1) is None


def test_payload_files_and_failure_modes():
    p = build_payload(datetime(2026, 12, 22, 8, 0), ROWS)
    assert p["report_time_et"] == "2026-12-22 08:00" and len(p["teams"]) == 4
    try:
        build_payload(datetime(2026, 12, 22, 8, 0), [row("12/22/2026", "Nonexistent Team", "A, B", "Out", "Rest")])
        raise AssertionError("an unparseable report must raise so the old file is kept")
    except ValueError:
        pass
    d = tempfile.mkdtemp()
    out, hist = os.path.join(d, "data", "injuries.json"), os.path.join(d, "hist.jsonl")
    write_json_atomic(out, p)
    append_history(hist, p)
    append_history(hist, p)
    assert json.load(open(out))["teams"][0]["team"] == "DET"
    assert len(open(hist).read().strip().split("\n")) == 2          # history only ever grows
    assert [f for f in os.listdir(os.path.dirname(out)) if f.endswith(".tmp")] == []


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok:", name)
