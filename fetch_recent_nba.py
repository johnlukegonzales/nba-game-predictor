"""
Extend nba_games.csv with more recent NBA seasons using the nba_api package.

Usage (run on your own machine, in the folder that has nba_games.csv):
    pip install nba_api pandas
    python fetch_recent_nba.py

Output: nba_games_extended.csv  (same row format as nba_games.csv: two rows per game,
one from each team's perspective). Point the notebook at this file instead.

Notes
- NBA.com only provides basic box-score stats here. The advanced and "_max" player
  columns in your original CSV don't exist for the new seasons, so the combined file
  keeps only the columns both sources share. Elo, net rating, rest and schedule
  features only need points, teams, dates and home/away, so they work unchanged.
- Team abbreviations are converted to the Basketball-Reference style your CSV uses
  (BKN->BRK, CHA->CHO, PHX->PHO) so Elo doesn't treat them as new teams.
- Playoffs are included, to match your original data, which runs into June.
"""
import time

import pandas as pd

OLD_CSV = "nba_games.csv"
OUT_CSV = "nba_games_extended.csv"

# Season strings are "start-end". Add "2026-27" only once it has enough games to be
# useful; a season with a few games will distort the walk-forward split.
SEASONS = ["2022-23", "2023-24", "2024-25", "2025-26"]
SEASON_TYPES = ["Regular Season", "Playoffs"]

ABBR_FIX = {"BKN": "BRK", "CHA": "CHO", "PHX": "PHO"}

STAT_MAP = {
    "MIN": "mp", "FGM": "fg", "FGA": "fga", "FG_PCT": "fg%",
    "FG3M": "3p", "FG3A": "3pa", "FG3_PCT": "3p%",
    "FTM": "ft", "FTA": "fta", "FT_PCT": "ft%",
    "OREB": "orb", "DREB": "drb", "REB": "trb",
    "AST": "ast", "STL": "stl", "BLK": "blk", "TOV": "tov", "PF": "pf",
    "PLUS_MINUS": "+/-", "PTS": "total",
}


def fetch_season(season, season_type, retries=3):
    from nba_api.stats.endpoints import leaguegamelog   # imported here so build_games is testable offline

    for attempt in range(retries):
        try:
            log = leaguegamelog.LeagueGameLog(
                season=season,
                season_type_all_star=season_type,
                player_or_team_abbreviation="T",      # team rows, not player rows
                timeout=60,
            )
            return log.get_data_frames()[0]
        except Exception as e:                        # NBA.com times out or rate-limits sometimes
            wait = 5 * (attempt + 1)
            print(f"  {season} {season_type}: {type(e).__name__}, retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"Could not fetch {season} {season_type}")


def build_games(raw):
    """raw: concatenated LeagueGameLog team rows, with a 'season' column (end year)."""
    d = raw.copy()
    d["date"] = pd.to_datetime(d["GAME_DATE"]).dt.strftime("%Y-%m-%d")
    d["team"] = d["TEAM_ABBREVIATION"].replace(ABBR_FIX)
    d["home"] = (~d["MATCHUP"].str.contains("@")).astype(int)   # "LAL vs. BOS" = home, "LAL @ BOS" = away
    d["won"] = d["WL"] == "W"

    stats = d[["GAME_ID", "team", "date", "season", "home", "won"] + list(STAT_MAP)].rename(columns=STAT_MAP)
    stats["pts"] = stats["total"]

    opp = (stats.drop(columns=["date", "season", "home", "won"])
                .rename(columns=lambda c: c if c == "GAME_ID" else f"{c}_opp"))
    out = stats.merge(opp, on="GAME_ID")
    out = out[out["team"] != out["team_opp"]].copy()
    out["home_opp"] = 1 - out["home"]

    n_games = stats["GAME_ID"].nunique()
    assert len(out) == 2 * n_games, f"expected {2 * n_games} rows, got {len(out)}"
    return out.drop(columns="GAME_ID")


def main():
    frames = []
    for season in SEASONS:
        for season_type in SEASON_TYPES:
            print("fetching", season, season_type)
            df = fetch_season(season, season_type)
            df["season"] = int(season[:4]) + 1          # your CSV labels 2015-16 as 2016
            frames.append(df)
            time.sleep(2)                                # be polite to the API

    new = build_games(pd.concat(frames, ignore_index=True))

    old = pd.read_csv(OLD_CSV, index_col=0)
    combined = pd.concat([old, new], join="inner", ignore_index=True)   # keep shared columns only
    combined["date"] = pd.to_datetime(combined["date"])
    combined = combined.sort_values(["date", "team"]).reset_index(drop=True)
    combined["date"] = combined["date"].dt.strftime("%Y-%m-%d")

    dropped = sorted(set(old.columns) - set(combined.columns))
    print(f"\nkept {combined.shape[1]} shared columns, dropped {len(dropped)} old-only columns")

    old_teams, new_teams = set(old["team"]), set(new["team"])
    if old_teams != new_teams:
        print("WARNING: team abbreviations differ.")
        print("  only in old:", sorted(old_teams - new_teams))
        print("  only in new:", sorted(new_teams - old_teams))

    print("games per season:\n", combined.groupby("season").size() // 2)
    combined.to_csv(OUT_CSV)
    print("saved", OUT_CSV)


if __name__ == "__main__":
    main()
