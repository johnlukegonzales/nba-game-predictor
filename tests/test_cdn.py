"""Offline tests for nba_cdn.py. The fixtures follow the field names of the real CDN files (as documented
in nba_api); `python verify_cdn.py` is what checks them against the live files.

Run:  python tests/test_cdn.py
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import nba_cdn  # noqa: E402
from fetch_recent_nba import build_games  # noqa: E402
from update_data import fetch_schedule, update_games  # noqa: E402
from update_players import build_player_rows, update_player_games  # noqa: E402


def stats(fgm=40, fga=85, tpm=12, tpa=33, ftm=15, fta=20, oreb=9, dreb=33, ast=24, stl=7, blk=5, tov=13, pf=18, pts=107):
    return {"fieldGoalsMade": fgm, "fieldGoalsAttempted": fga, "threePointersMade": tpm, "threePointersAttempted": tpa,
            "freeThrowsMade": ftm, "freeThrowsAttempted": fta, "reboundsOffensive": oreb, "reboundsDefensive": dreb,
            "reboundsTotal": oreb + dreb, "assists": ast, "steals": stl, "blocks": blk, "turnovers": tov,
            "turnoversTotal": tov + 1, "foulsPersonal": pf, "points": pts}


def player(pid, name, minutes="PT30M00.00S", played="1", **kw):
    return {"personId": pid, "name": name, "status": "ACTIVE" if played == "1" else "INACTIVE", "played": played,
            "statistics": {**stats(fgm=6, fga=12, ftm=3, fta=4, oreb=1, dreb=5, ast=4, stl=1, blk=0, tov=2, pf=2, pts=15),
                           "minutes": minutes, **kw}}


def box(game_id, home, away, hs, as_, status=3, period=4, players_home=None):
    team = lambda tri, score, pl: {"teamTricode": tri, "score": score, "players": pl, "statistics": stats(pts=score)}
    return {"game": {"gameId": game_id, "gameStatus": status, "period": period, "regulationPeriods": 4,
                     "homeTeam": team(home, hs, players_home or [player(1, "Home Star"), player(2, "Home DNP", "", "0")]),
                     "awayTeam": team(away, as_, [player(3, "Away Guy", "PT12M30.00S")])}}


def game(gid, date, tip, status, home, away, seq=1):
    return {"gameId": gid, "gameStatus": status, "gameSequence": seq, "gameDateEst": f"{date}T00:00:00Z",
            "gameDateTimeEst": f"{date}T{tip}:00Z", "homeTeam": {"teamTricode": home}, "awayTeam": {"teamTricode": away}}


SCHEDULE = {"leagueSchedule": {"seasonYear": "2026-27", "gameDates": [
    {"gameDate": "12/18/2026", "games": [game("0022600100", "2026-12-18", "19:30", 3, "BOS", "NYK", 1)]},
    {"gameDate": "12/19/2026", "games": [game("0022600101", "2026-12-19", "20:00", 3, "BKN", "CHA", 2),
                                         game("0012600001", "2026-12-19", "19:00", 3, "BOS", "LAL", 1)]},   # preseason id
    {"gameDate": "12/20/2026", "games": [game("0022600102", "2026-12-20", "22:30", 2, "PHX", "LAL", 3)]},    # still live
    {"gameDate": "12/22/2026", "games": [game("0022600103", "2026-12-22", "22:30", 1, "GSW", "DAL", 2),
                                         game("0022600104", "2026-12-22", "19:00", 1, "WAS", "TOR", 1)]}]}}
BOXES = {"0022600100": box("0022600100", "BOS", "NYK", 110, 104),
         "0022600101": box("0022600101", "BKN", "CHA", 99, 101, period=5)}      # overtime, away team wins


def getter(url):
    if url == nba_cdn.SCHEDULE_URL:
        return SCHEDULE
    return BOXES[url.rsplit("boxscore_", 1)[1][:-5]]


def setup_module():
    nba_cdn._BOX.clear()


def test_schedule_parsing_nested_and_flattened():
    season, s = nba_cdn.parse_schedule(SCHEDULE)
    assert season == "2026-27" and len(s) == 6
    row = s[s["game_id"] == "0022600104"].iloc[0]
    assert (row["date"], row["tip_et"], row["status"], row["home"], row["away"]) == ("2026-12-22", "19:00", 1, "WAS", "TOR")
    flat = {"leagueSchedule": {"seasonYear": "2026-27", "games": [
        {"gameId": "0022600104", "gameStatus": 1, "gameSequence": 1, "gameDateEst": "2026-12-22T00:00:00Z",
         "gameDateTimeEst": "2026-12-22T19:00:00Z", "homeTeam_teamTricode": "WAS", "awayTeam_teamTricode": "TOR"}]}}
    assert nba_cdn.parse_schedule(flat)[1].iloc[0]["home"] == "WAS"
    try:
        nba_cdn.parse_schedule({"unexpected": 1})
        raise AssertionError("an unrecognised file must raise, not return nothing")
    except ValueError as e:
        assert "unexpected" in str(e)


def test_box_score_becomes_team_and_player_rows():
    team_raw, player_raw = nba_cdn.box_to_raw(BOXES["0022600101"], "2026-12-19")
    t = build_games(team_raw.assign(season=2027))
    home, away = t[t["team"] == "BRK"].iloc[0], t[t["team"] == "CHO"].iloc[0]     # BKN / CHA become the CSV's BRK / CHO
    assert (home["home"], away["home"]) == (1, 0) and (home["won"], away["won"]) == (False, True)
    assert home["total"] == 99 and home["total_opp"] == 101 and home["mp"] == 265       # one overtime
    assert home["fg%"] == round(40 / 85, 3) and home["tov"] == 14                       # turnoversTotal, includes team TOs
    assert home["trb"] == 42 and home["+/-"] == -2 and away["+/-"] == 2
    p = build_player_rows(player_raw.assign(WL=player_raw["WL"]))
    assert sorted(p["player"]) == ["Away Guy", "Home Star"]                             # the DNP is not a row
    star = p[p["player"] == "Home Star"].iloc[0]
    # Game Score: 15 + .4*6 - .7*12 - .4*(4-3) + .7*1 + .3*5 + 1 + .7*4 + 0 - .4*2 - 2 = 11.8
    assert star["min"] == 30.0 and star["gmsc"] == 11.8 and star["team"] == "BRK"
    assert nba_cdn.box_to_raw(box("x", "A", "B", 1, 0, status=2), "2026-12-20") == (None, None)


def test_fetchers_only_return_finished_games_in_scope():
    nba_cdn._BOX.clear()
    f = nba_cdn.team_fetcher(since=pd.Timestamp("2026-12-19"), getter=getter)
    raw = f("2026-27", "Regular Season")
    assert set(raw["GAME_ID"]) == {"0022600101"}                    # not 12-18 (before since), preseason, live or future games
    assert len(f("2026-27", "Playoffs")) == 0
    assert len(f("2025-26", "Regular Season")) == 0                 # the CDN only knows the current season
    pf = nba_cdn.player_fetcher(since=pd.Timestamp("2026-12-18"), getter=getter)
    assert set(pf("2026-27", "Regular Season")["GAME_ID"]) == {"0022600100", "0022600101"}


def test_scoreboard_feeds_fetch_schedule_with_tip_times():
    s = fetch_schedule("2026-12-22", scoreboard=lambda d: nba_cdn.cdn_scoreboard(d, getter=getter))
    got = s.sort_values("seq")[["home_team", "away_team", "tip_et", "seq"]].values.tolist()
    assert got == [["WAS", "TOR", "19:00", 1], ["GSW", "DAL", "22:30", 2]]
    assert (s["season"] == 2027).all()
    assert fetch_schedule("2026-12-25", scoreboard=lambda d: nba_cdn.cdn_scoreboard(d, getter=getter)).empty


def test_update_games_and_players_end_to_end_from_cdn():
    nba_cdn._BOX.clear()
    seed = [nba_cdn.box_to_raw(box(f"00226000{i:02d}", t[0], t[1], 100, 90), "2026-12-10")[0].assign(season=2027)
            for i, t in enumerate([("BOS", "NYK"), ("BKN", "CHA"), ("PHX", "LAL")])]
    old = build_games(pd.concat(seed, ignore_index=True))
    old.index.name = None
    new, n = update_games(old.reset_index(drop=True), "2026-12-22",
                          fetcher=nba_cdn.team_fetcher(since=pd.Timestamp("2026-12-10"), getter=getter))
    assert n == 2 and set(new["date"]) >= {"2026-12-18", "2026-12-19"}
    assert {"BRK", "CHO"} <= set(new["team"])                        # BKN / CHA converted to the CSV's codes
    again, n2 = update_games(new, "2026-12-22", fetcher=nba_cdn.team_fetcher(since=pd.Timestamp("2026-12-10"), getter=getter))
    assert n2 == 0
    pg, k = update_player_games(None, "2026-12-22", ["2026-27"],
                                fetcher=nba_cdn.player_fetcher(since=pd.Timestamp("2026-12-10"), getter=getter))
    assert k == 4 and set(pg["team"]) == {"BOS", "NYK", "BRK", "CHO"}
    _, k2 = update_player_games(pg, "2026-12-22", ["2026-27"],
                                fetcher=nba_cdn.player_fetcher(since=pd.Timestamp("2026-12-10"), getter=getter))
    assert k2 == 0


def test_verify_cdn_passes_on_matching_data_and_flags_differences():
    import contextlib
    import io
    import tempfile
    import verify_cdn
    from update_players import save_player_games

    def run(csv, players):
        nba_cdn._BOX.clear()
        original, nba_cdn.get_json = nba_cdn.get_json, getter
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                verify_cdn.main(csv, players, days=5, compare=True)
        finally:
            nba_cdn.get_json = original
        return out.getvalue()

    d = tempfile.mkdtemp()
    raws = [nba_cdn.box_to_raw(BOXES[g], dt) for g, dt in (("0022600100", "2026-12-18"), ("0022600101", "2026-12-19"))]
    team_raw = pd.concat([r[0] for r in raws], ignore_index=True)
    teams = build_games(team_raw.assign(season=2027)).reset_index(drop=True)
    csv, pl = os.path.join(d, "g.csv"), os.path.join(d, "p.csv.gz")
    teams.to_csv(csv)
    save_player_games(build_player_rows(pd.concat([r[1] for r in raws], ignore_index=True)), pl)

    good = run(csv, pl)
    assert "all " in good and "match on every row" in good and "RESULT: PASS" in good, good

    bad_teams = teams.copy()
    bad_teams.loc[bad_teams["team"] == "BOS", "tov"] += 3                 # e.g. a different turnover definition
    bad_teams = bad_teams[bad_teams["team"] != "NYK"]                     # and a game row missing from the CSV
    bad_teams.to_csv(csv)
    flagged = run(csv, pl)
    assert "RESULT: DIFFERENCES FOUND" in flagged and "tov" in flagged and "only in the CDN" in flagged, flagged


def test_request_headers_match_the_set_the_cdn_accepted():
    # tested from GitHub Actions: only this nba_api-style set got 200; Chrome UA, curl and python-default got 403
    assert nba_cdn.HEADERS["User-Agent"].startswith("Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:158.0) Gecko/")
    assert nba_cdn.HEADERS["Referer"] == "https://www.nba.com/"
    assert "Origin" not in nba_cdn.HEADERS and "Chrome" not in nba_cdn.HEADERS["User-Agent"]


def test_verifier_separates_newer_rows_small_diffs_and_systematic_diffs():
    import contextlib
    import io
    import verify_cdn

    def run(old, new):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            ok = verify_cdn.compare_teams(old, new, pd.Timestamp("2026-12-01"))
        return ok, out.getvalue()

    days = pd.date_range("2026-12-01", periods=50).strftime("%Y-%m-%d")
    old = pd.DataFrame({"date": days, "team": "BOS", "stl": 7, "trb": 40, "total": 100})
    # 1. the CDN is newer than the CSV: extra later rows are expected, not a failure
    newer = pd.concat([old, pd.DataFrame({"date": ["2027-03-01"], "team": ["BOS"], "stl": 7, "trb": 40, "total": 90})])   # after the last CSV date
    ok, text = run(old, newer)
    assert ok and "newer than your CSV" in text and "all shared columns match" in text, text
    # 2. one row off by one in 50 (a box-score correction): reported, but not a failure
    fixed = old.copy()
    fixed.loc[3, "stl"] = 8
    ok, text = run(old, fixed)
    assert ok and "small differences" in text and "stl" in text and "SYSTEMATIC" not in text, text
    # 3. a column that differs on every row (like total rebounds did): a mapping problem
    wrong = old.copy()
    wrong["trb"] = wrong["trb"] + 5
    ok, text = run(old, wrong)
    assert (not ok) and "SYSTEMATIC" in text and "examples for trb" in text, text
    # 4. a game inside the CSV's date range that the CSV lacks is a real gap
    gap = pd.concat([old, pd.DataFrame({"date": ["2026-12-10"], "team": ["NYK"], "stl": 7, "trb": 40, "total": 90})])
    ok, text = run(old, gap)
    assert (not ok) and "your CSV is missing these games" in text, text


if __name__ == "__main__":
    setup_module()
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok:", name)
