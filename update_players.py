"""Keep data/player_games.csv.gz current: one row per player per game he played.

    python update_players.py --backfill     # once: every season in your team CSV (about 22 API calls)
    python update_players.py                # daily: only the days since the file's last game

Columns: date, team, player_id, player, min, gmsc   (gmsc = Hollinger Game Score, our measure of a player's form)
Same rules as the team updater: finished games only, dated before today (US/Eastern), existing rows never
overwritten, file replaced atomically.
"""
import argparse
import datetime as dt
import os
import tempfile
import time
from zoneinfo import ZoneInfo

import pandas as pd

from fetch_recent_nba import ABBR_FIX, SEASON_TYPES
from update_data import season_strings, use_cdn

COLS = ["date", "team", "player_id", "player", "min", "gmsc"]


def game_score(d):
    """Hollinger Game Score from a LeagueGameLog player frame."""
    return (d["PTS"] + 0.4 * d["FGM"] - 0.7 * d["FGA"] - 0.4 * (d["FTA"] - d["FTM"])
            + 0.7 * d["OREB"] + 0.3 * d["DREB"] + d["STL"] + 0.7 * d["AST"] + 0.7 * d["BLK"]
            - 0.4 * d["PF"] - d["TOV"])


def _iso(dates):
    """Any mix of Timestamps and 'YYYY-MM-DD' / 'YYYY-MM-DD 00:00:00' strings -> one 'YYYY-MM-DD' format."""
    return pd.to_datetime(dates, format="mixed").dt.strftime("%Y-%m-%d")


def build_player_rows(raw):
    d = raw[raw["WL"].isin(["W", "L"]) & (raw["MIN"].fillna(0) > 0)]
    return pd.DataFrame({
        "date": pd.to_datetime(d["GAME_DATE"]).dt.strftime("%Y-%m-%d"),
        "team": d["TEAM_ABBREVIATION"].replace(ABBR_FIX),
        "player_id": d["PLAYER_ID"].astype(int),
        "player": d["PLAYER_NAME"],
        "min": d["MIN"].astype(float).round(1),
        "gmsc": game_score(d).astype(float).round(1),
    }).reset_index(drop=True)[COLS]


def fetch_player_season(season, season_type, retries=3):
    from nba_api.stats.endpoints import leaguegamelog       # imported here so the logic is testable offline
    for attempt in range(retries):
        try:
            return leaguegamelog.LeagueGameLog(season=season, season_type_all_star=season_type,
                                               player_or_team_abbreviation="P", timeout=90).get_data_frames()[0]
        except Exception as e:
            wait = 5 * (attempt + 1)
            print(f"  {season} {season_type}: {type(e).__name__}, retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"Could not fetch player logs for {season} {season_type}")


def update_player_games(old, today, seasons, fetcher=fetch_player_season, pause=0.0):
    """Returns (combined, n_new_rows). `old` may be None (first run)."""
    today = pd.Timestamp(today).normalize()
    if old is not None and len(old):
        old = old.assign(date=_iso(old["date"]))             # the file is read back with real dates; keep one string format
    frames = []
    for season in seasons:
        for season_type in SEASON_TYPES:
            raw = fetcher(season, season_type)
            if raw is not None and len(raw):
                frames.append(raw)
            if pause:
                time.sleep(pause)
    if not frames:
        return old, 0
    raw = pd.concat(frames, ignore_index=True)
    new = build_player_rows(raw[pd.to_datetime(raw["GAME_DATE"]) < today])
    key = lambda d: d["date"].astype(str) + "|" + d["team"].astype(str) + "|" + d["player_id"].astype(str)
    if old is not None and len(old):
        new = new[~key(new).isin(set(key(old)))]
    if new.empty:
        return old, 0
    combined = new if old is None or len(old) == 0 else pd.concat([old, new], ignore_index=True)
    combined = combined.sort_values(["date", "team", "player_id"]).reset_index(drop=True)
    return combined, len(new)


def load_player_games(path):
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], format="mixed")          # tolerates files that mix both date formats
    return df


def save_player_games(df, path):
    df = df.assign(date=_iso(df["date"]))                            # always 'YYYY-MM-DD', never with a time
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)), suffix=".tmp")
    os.close(fd)
    try:
        df.to_csv(tmp, index=False, compression="gzip" if path.endswith(".gz") else None)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def main(team_csv, out, backfill):
    today = pd.Timestamp(dt.datetime.now(ZoneInfo("America/New_York")).date())
    old = load_player_games(out) if os.path.exists(out) else None
    if old is None and not backfill:
        print(f"{out} does not exist yet. Run once with --backfill to download every season.")
        return
    if backfill:
        team = pd.read_csv(team_csv, usecols=["date", "season"])
        labels = sorted(team["season"].unique())
        seasons = [f"{L - 1}-{L % 100:02d}" for L in labels]
        seasons += [s for s in season_strings(pd.to_datetime(team["date"]).max(), today) if s not in seasons]
    else:
        seasons = season_strings(old["date"].max(), today)
    print("seasons:", seasons[0], "to", seasons[-1], f"({len(seasons)})")
    if use_cdn():
        if backfill:
            print("Backfill needs the stats API, which cloud servers can't reach. Run it on your own computer.")
            return
        from nba_cdn import player_fetcher
        fetcher, pause = player_fetcher(since=old["date"].max() - pd.Timedelta(days=3)), 0.0
    else:
        fetcher, pause = fetch_player_season, 2.0
    combined, n = update_player_games(old, today, seasons, fetcher=fetcher, pause=pause)
    if n:
        save_player_games(combined, out)
    total = 0 if combined is None else len(combined)
    print(f"added {n:,} player-game rows; file now has {total:,} rows"
          + (f", through {pd.to_datetime(combined['date']).max().date()}" if total else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--team-csv", default="data/nba_games_extended.csv")
    ap.add_argument("--out", default="data/player_games.csv.gz")
    ap.add_argument("--backfill", action="store_true")
    a = ap.parse_args()
    main(a.team_csv, a.out, a.backfill)
