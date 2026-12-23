"""Offline tests for the updater and the prediction log (no network).

Run:  python tests/test_updater.py
"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fetch_recent_nba import STAT_MAP, build_games  # noqa: E402
from predict import LOG_COLUMNS, append_to_log, fill_outcomes  # noqa: E402
from update_data import (completed_only, fetch_schedule, parse_tip, save_atomic,  # noqa: E402
                         save_schedule, season_label, season_strings, update_games)

RNG = np.random.default_rng(0)
# API abbreviations; BKN/CHA/PHX must become BRK/CHO/PHO
API_TEAMS = ["BOS", "NYK", "BKN", "CHA", "PHX", "LAL"]


def fake_log(games, season):
    """games: list of (date, home, away, home_win, finished). Returns LeagueGameLog-style rows."""
    rows = []
    for i, (date, h, a, home_win, finished) in enumerate(games):
        gid = f"00{season}{i:04d}"
        for team, opp, home, win in ((h, a, True, home_win), (a, h, False, not home_win)):
            r = {"GAME_ID": gid, "GAME_DATE": date, "TEAM_ABBREVIATION": team,
                 "MATCHUP": f"{team} vs. {opp}" if home else f"{team} @ {opp}",
                 "WL": ("W" if win else "L") if finished else None}
            for k in STAT_MAP:
                r[k] = float(RNG.integers(1, 120))
            rows.append(r)
    return pd.DataFrame(rows)


def make_old():
    raw = fake_log([("2026-06-10", "BOS", "NYK", True, True), ("2026-06-11", "BKN", "CHA", True, True),
                    ("2026-06-12", "LAL", "PHX", False, True)], 2025)
    raw["season"] = 2026
    old = build_games(raw)
    old.index.name = None
    return old.reset_index(drop=True)


def fetcher_factory(per_season):
    calls = []

    def fetcher(season, season_type):
        calls.append((season, season_type))
        return per_season.get((season, season_type), pd.DataFrame())
    fetcher.calls = calls
    return fetcher


def test_season_helpers():
    assert season_strings("2026-06-13", "2026-12-20") == ["2025-26", "2026-27"]
    assert season_label("2026-27") == 2027 and season_label("2015-16") == 2016


def test_update_adds_only_finished_games_before_today():
    old = make_old()
    new_raw = fake_log([
        ("2026-12-18", "BOS", "BKN", True, True),
        ("2026-12-19", "CHA", "LAL", False, True),
        ("2026-12-19", "NYK", "PHX", True, False),     # still in progress -> excluded
        ("2026-12-20", "BOS", "NYK", True, True),      # today -> excluded
    ], 2026)
    f = fetcher_factory({("2026-27", "Regular Season"): new_raw})
    out, n = update_games(old, "2026-12-20", fetcher=f)
    assert n == 2, n
    added = out[~out.index.isin(old.index) & (out["date"] > "2026-06-30")]
    assert set(added["date"]) == {"2026-12-18", "2026-12-19"}
    assert (out[out["date"] > "2026-06-30"]["season"] == 2027).all()
    assert {"BRK", "CHO"} <= set(out["team"]) and not ({"BKN", "CHA"} & set(out["team"]))
    # both seasons that touch the gap were requested
    assert {s for s, _ in f.calls} == {"2025-26", "2026-27"}
    # sorted by date, two rows per game, home flags complementary
    assert out["date"].is_monotonic_increasing
    g = added.groupby(["date", "team"]).size()
    assert (g == 1).all() and len(added) == 4


def test_update_is_idempotent_and_never_overwrites():
    old = make_old()
    raw = fake_log([("2026-12-18", "BOS", "NYK", True, True)], 2026)
    f = fetcher_factory({("2026-27", "Regular Season"): raw})
    once, n1 = update_games(old, "2026-12-20", fetcher=f)
    twice, n2 = update_games(once, "2026-12-20", fetcher=f)
    assert (n1, n2) == (1, 0)
    pd.testing.assert_frame_equal(once, twice)
    # tampered API data for an existing game must not replace the stored row
    raw2 = raw.copy()
    raw2["PTS"] = 999.0
    f2 = fetcher_factory({("2026-27", "Regular Season"): raw2})
    thrice, n3 = update_games(once, "2026-12-20", fetcher=f2)
    assert n3 == 0 and (thrice["total"] < 999).all()


def test_unknown_team_and_missing_columns_are_rejected():
    old = make_old()
    raw = fake_log([("2026-12-18", "BOS", "ZZZ", True, True)], 2026)
    try:
        update_games(old, "2026-12-20", fetcher=fetcher_factory({("2026-27", "Regular Season"): raw}))
        raise AssertionError("unknown team should raise")
    except ValueError as e:
        assert "ZZZ" in str(e)
    raw = fake_log([("2026-12-18", "BOS", "NYK", True, True)], 2026).drop(columns=["FG_PCT"])
    try:
        update_games(old, "2026-12-20", fetcher=fetcher_factory({("2026-27", "Regular Season"): raw}))
        raise AssertionError("missing column should raise")
    except (ValueError, KeyError):
        pass


def test_no_new_games_returns_input():
    old = make_old()
    out, n = update_games(old, "2026-12-20", fetcher=fetcher_factory({}))
    assert n == 0 and out is old


def test_completed_only_drops_partial_games():
    raw = fake_log([("2026-12-19", "BOS", "NYK", True, True)], 2026)
    raw = pd.concat([raw, raw.iloc[:1].assign(GAME_ID="x", TEAM_ABBREVIATION="LAL")])   # lone row
    assert set(completed_only(raw)["GAME_ID"]) == {raw["GAME_ID"].iloc[0]}


def test_save_atomic_roundtrip():
    old = make_old()
    path = os.path.join(tempfile.mkdtemp(), "g.csv")
    save_atomic(old, path)
    back = pd.read_csv(path, index_col=0)
    assert list(back.columns) == list(old.columns) and len(back) == len(old)
    assert [f for f in os.listdir(os.path.dirname(path)) if f.endswith(".tmp")] == []


def test_fetch_schedule_maps_ids_and_abbreviations():
    header = pd.DataFrame({"HOME_TEAM_ID": [1, 3, 1], "VISITOR_TEAM_ID": [2, 4, 2]})   # one duplicate row
    abbr = {1: "BKN", 2: "BOS", 3: "PHX", 4: "LAL"}
    s = fetch_schedule("2026-12-20", scoreboard=lambda d: (header, abbr))
    assert s[["home_team", "away_team"]].values.tolist() == [["BRK", "BOS"], ["PHO", "LAL"]]
    assert (s["season"] == 2027).all() and (s["date"] == pd.Timestamp("2026-12-20")).all()
    empty = fetch_schedule("2026-12-20", scoreboard=lambda d: (pd.DataFrame(), abbr))
    assert empty.empty and list(empty.columns) == ["date", "home_team", "away_team", "season", "tip_et", "seq"]


def test_parse_tip():
    assert parse_tip("8:00 pm ET") == "20:00" and parse_tip("12:30 pm ET") == "12:30"
    assert parse_tip("12:00 am ET") == "00:00" and parse_tip("7:30 PM ET") == "19:30"
    assert parse_tip("Final") is None and parse_tip("Q2 5:12") is None and parse_tip(None) is None


def test_schedule_times_and_schedule_file():
    header = pd.DataFrame({"HOME_TEAM_ID": [3, 1], "VISITOR_TEAM_ID": [4, 2],
                           "GAME_STATUS_TEXT": ["10:30 pm ET", "Final"], "GAME_SEQUENCE": [2, 1]})
    abbr = {1: "BKN", 2: "BOS", 3: "PHX", 4: "LAL"}
    s = fetch_schedule("2026-12-22", scoreboard=lambda d: (header, abbr))
    assert s["tip_et"].iloc[0] == "22:30" and pd.isna(s["tip_et"].iloc[1]) and s["seq"].tolist() == [2, 1]
    path = os.path.join(tempfile.mkdtemp(), "schedule.json")
    save_schedule(path, s)
    import json
    data = json.load(open(path))["days"]["2026-12-22"]
    assert data[0] == {"home": "PHO", "away": "LAL", "tip_et": "22:30", "seq": 2} and data[1]["tip_et"] is None
    for i in range(20):                                   # old days are trimmed, new days merged in
        d = (pd.Timestamp("2027-01-01") + pd.Timedelta(days=i)).strftime("%Y-%m-%d")
        save_schedule(path, s.assign(date=pd.Timestamp(d)))
    days = json.load(open(path))["days"]
    assert len(days) == 14 and "2026-12-22" not in days and "2027-01-20" in days


def _preds(day, pairs, p=0.6):
    return pd.DataFrame({"game_date": day, "home_team": [h for h, _ in pairs], "away_team": [a for _, a in pairs],
                         "p_home": p, "model_version": "v1", "trained_through": "2026-06-13",
                         "predicted_at_utc": "2026-12-20T14:00:00+00:00", "home_won": pd.NA})[LOG_COLUMNS]


def test_log_append_then_fill_outcomes():
    path = os.path.join(tempfile.mkdtemp(), "log.csv")
    assert append_to_log(path, _preds("2026-12-20", [("BOS", "NYK"), ("LAL", "PHO")])) == 2
    assert append_to_log(path, _preds("2026-12-21", [("BRK", "CHO")])) == 1      # new day appends
    assert append_to_log(path, _preds("2026-12-20", [("BOS", "NYK")], p=0.99)) == 0   # no overwrite
    log = pd.read_csv(path)
    assert len(log) == 3 and (log["p_home"] == 0.6).all() and log["home_won"].isna().all()

    results = pd.DataFrame({"game_date": ["2026-12-20", "2026-12-20"], "home_team": ["BOS", "LAL"],
                            "away_team": ["NYK", "PHO"], "home_won": [1, 0]})
    fill_outcomes(path, results)
    log = pd.read_csv(path)
    assert log.set_index(["home_team"])["home_won"].to_dict()["BOS"] == 1
    assert log.set_index(["home_team"])["home_won"].to_dict()["LAL"] == 0
    assert log[log["game_date"] == "2026-12-21"]["home_won"].isna().all()       # not played yet
    assert (log["p_home"] == 0.6).all()                                           # predictions untouched


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok:", name)
