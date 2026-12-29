"""Check the cdn.nba.com data against what you already have. Run it on your own computer, where both the stats
API (which produced your CSV) and the CDN are reachable:

    python verify_cdn.py --days 14               # compare CDN rows with your CSV and player table
    python verify_cdn.py --no-compare --days 3   # CDN only: parse recent games and print what it found

A PASS means the cloud job will add rows that match the ones you already have. Anything else prints exactly
which columns or games differ, so the mapping in nba_cdn.py can be corrected before you rely on it.
"""
import argparse
import os

import pandas as pd

import nba_cdn
from fetch_recent_nba import build_games
from update_players import build_player_rows, load_player_games

PCT_COLS = {"fg%", "fg%_opp", "3p%", "3p%_opp", "ft%", "ft%_opp"}


def fetch(since):
    season, sched = nba_cdn.parse_schedule(nba_cdn.get_json(nba_cdn.SCHEDULE_URL))
    teams, players = [], []
    tf, pf = nba_cdn.team_fetcher(since), nba_cdn.player_fetcher(since)
    for season_type in nba_cdn.GAME_PREFIX:
        t, p = tf(season, season_type), pf(season, season_type)
        if len(t):
            teams.append(t)
        if len(p):
            players.append(p)
    return season, sched, (pd.concat(teams, ignore_index=True) if teams else pd.DataFrame()), \
        (pd.concat(players, ignore_index=True) if players else pd.DataFrame())


def split_newer(m, last_csv_date):
    """Rows only in the CDN dated after the last game in your CSV are just newer data, not a mismatch."""
    only_cdn = m[m["_merge"] == "right_only"]
    dates = pd.to_datetime(only_cdn["date"])
    return only_cdn[dates <= last_csv_date], only_cdn[dates > last_csv_date]


def compare_teams(old, new, since):
    last_csv = pd.to_datetime(old["date"]).max()
    old = old[pd.to_datetime(old["date"]) >= since]
    key = ["date", "team"]
    m = old.merge(new, on=key, how="outer", suffixes=("_csv", "_cdn"), indicator=True)
    only_csv = m[m["_merge"] == "left_only"]
    both = m[m["_merge"] == "both"]
    gaps, newer = split_newer(m, last_csv)
    print(f"\nTEAM ROWS since {since.date()}: csv {len(old)} | cdn {len(new)} | matched {len(both)} | "
          f"only in csv {len(only_csv)} | only in cdn {len(gaps)} (plus {len(newer)} newer than your CSV, which is expected)")
    ok = len(only_csv) == 0 and len(gaps) == 0 and len(both) > 0
    for label, frame in (("only in your CSV (the CDN is missing these games)", only_csv),
                         ("only in the CDN (your CSV is missing these games)", gaps)):
        if len(frame):
            print(f"  {label}:", sorted(set(zip(frame["date"], frame["team"])))[:8])
    systematic, minor = [], []
    for c in [c for c in old.columns if c not in key and c + "_cdn" in both.columns and c != "season"]:
        a = pd.to_numeric(both[c + "_csv"], errors="coerce").astype(float)        # yes/no columns (won, home) become 0/1
        b = pd.to_numeric(both[c + "_cdn"], errors="coerce").astype(float)
        tol = 0.0015 if c in PCT_COLS else (0.5 if c == "mp" else 1e-9)
        bad = (a - b).abs() > tol
        if bad.any():
            row = (c, float((a - b).abs().max()), int(bad.sum()), f"{bad.mean():.0%}")
            (systematic if bad.mean() > 0.05 else minor).append(row)
    cols = ["column", "max_abs_diff", "rows_differing", "share"]
    if minor:
        print("  small differences (a few rows; usually the NBA correcting a box score after the fact):\n"
              + pd.DataFrame(minor, columns=cols).to_string(index=False))
    if systematic:
        ok = False
        print("  SYSTEMATIC differences (many rows, so a mapping problem):\n" + pd.DataFrame(systematic, columns=cols).to_string(index=False))
        for c, *_ in systematic[:3]:
            ex = both[["date", "team", c + "_csv", c + "_cdn"]].head(4)
            print(f"  examples for {c}:\n" + ex.to_string(index=False))
    if not systematic and not minor:
        print("  all shared columns match on every row")
    return ok


def compare_players(old, new, since):
    last_csv = old["date"].max()
    old = old[old["date"] >= since].copy()
    new = new.copy()
    new["date"] = pd.to_datetime(new["date"])
    key = ["date", "team", "player_id"]
    m = old.merge(new, on=key, how="outer", suffixes=("_csv", "_cdn"), indicator=True)
    both = m[m["_merge"] == "both"]
    only_csv = (m["_merge"] == "left_only").sum()
    only_cdn = m[m["_merge"] == "right_only"]
    gaps, newer = only_cdn[only_cdn["date"] <= last_csv], only_cdn[only_cdn["date"] > last_csv]
    print(f"\nPLAYER ROWS since {since.date()}: csv {len(old)} | cdn {len(new)} | matched {len(both)} | "
          f"only in csv {only_csv} | only in cdn {len(gaps)} (plus {len(newer)} newer than your CSV, which is expected)")
    min_bad = ((both["min_csv"] - both["min_cdn"]).abs() > 1.0).sum()       # the stats API rounds minutes to whole numbers
    gm_bad = ((both["gmsc_csv"] - both["gmsc_cdn"]).abs() > 0.15).sum()
    n = max(1, len(both))
    print(f"  minutes differing by more than 1: {min_bad} | game score differing by more than 0.15: {gm_bad} "
          f"({gm_bad / n:.1%} of matched rows; box-score corrections explain a few)")
    return (only_csv + len(gaps)) / max(1, len(both) + only_csv + len(gaps)) < 0.01 and gm_bad / n < 0.03 and min_bad / n < 0.02


def main(csv, players, days, compare):
    old = pd.read_csv(csv, index_col=0)
    since = pd.to_datetime(old["date"]).max() - pd.Timedelta(days=days)
    season, sched, team_raw, player_raw = fetch(since)
    print(f"CDN schedule: season {season}, {len(sched)} games "
          f"({(sched['status'] == 3).sum()} final, {(sched['status'] == 1).sum()} scheduled); "
          f"fetched {team_raw['GAME_ID'].nunique() if len(team_raw) else 0} finished game(s) since {since.date()}")
    if team_raw.empty:
        print("RESULT: nothing fetched. Check the dates or that the CDN is reachable.")
        return
    new_teams = build_games(team_raw.assign(season=nba_cdn_season_label(season)))
    new_players = build_player_rows(player_raw)
    if not compare:
        print("\nsample team rows:\n", new_teams.head(4).T.head(14).to_string())
        print("\nsample player rows:\n", new_players.head(4).to_string(index=False))
        print("\nRESULT: parsed OK (comparison skipped).")
        return
    ok = compare_teams(old, new_teams, since)
    if players and os.path.exists(players):
        ok = compare_players(load_player_games(players), new_players, since) and ok
    else:
        print("\n(player table not found, skipping the player comparison)")
    print("\nRESULT:", "PASS: the CDN rows match your existing data" if ok
          else "DIFFERENCES FOUND: send me the output above")


def nba_cdn_season_label(season):
    return int(season[:4]) + 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/nba_games_extended.csv")
    ap.add_argument("--players", default="data/player_games.csv.gz")
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--no-compare", action="store_true")
    a = ap.parse_args()
    main(a.csv, a.players, a.days, not a.no_compare)
