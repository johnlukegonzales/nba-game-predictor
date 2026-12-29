"""Keep nba_games_extended.csv current, and fetch today's schedule.

Reuses fetch_season / build_games from fetch_recent_nba.py (keep that file in the
same folder). Everything that touches the network is a small injectable function,
so the merge logic is tested offline in tests/test_updater.py.

Rules the updater follows
- Only *finished* games are added (a game still in progress has no result yet).
- Only games dated strictly before `today` (US/Eastern) are added, so history
  never contains the day being predicted.
- Rows already in the file (same date + team) are never overwritten.
- The file is replaced atomically, so a crash can't leave a half-written CSV.
"""
import json
import os
import re
import tempfile

import pandas as pd

from fetch_recent_nba import ABBR_FIX, SEASON_TYPES, build_games, fetch_season


def use_cdn():
    """NBA_SOURCE=cdn switches the daily update to the static files on cdn.nba.com (see nba_cdn.py).
    Unset (the default) keeps using the stats API, which is what works on your own computer."""
    return os.environ.get("NBA_SOURCE", "stats").strip().lower() == "cdn"


def season_string(day):
    """NBA season containing `day`, e.g. 2026-12-20 -> '2026-27' (season starts in October)."""
    y = day.year if day.month >= 10 else day.year - 1
    return f"{y}-{(y + 1) % 100:02d}"


def season_strings(start, end):
    """Every NBA season touched between two dates, oldest first."""
    out = []
    for p in pd.period_range(pd.Timestamp(start), pd.Timestamp(end), freq="M"):
        s = season_string(p.start_time)
        if s not in out:
            out.append(s)
    return out


def season_label(season):
    """'2026-27' -> 2027, matching the CSV's convention (2015-16 is labelled 2016)."""
    return int(season[:4]) + 1


def completed_only(raw):
    """Drop games that are unfinished or missing a team row (e.g. in progress)."""
    raw = raw[raw["WL"].isin(["W", "L"])]
    two_rows = raw.groupby("GAME_ID")["TEAM_ABBREVIATION"].transform("size") == 2
    return raw[two_rows]


def update_games(old, today, fetcher=None):
    """Return (updated_dataframe, n_new_games). `old` is the CSV as read with index_col=0."""
    today = pd.Timestamp(today).normalize()
    last = pd.to_datetime(old["date"]).max()
    if fetcher is None:
        if use_cdn():
            from nba_cdn import team_fetcher
            fetcher = team_fetcher(since=last - pd.Timedelta(days=3))     # a few days back to catch anything missed
        else:
            fetcher = fetch_season

    frames = []
    for season in season_strings(last, today):
        for season_type in SEASON_TYPES:
            df = fetcher(season, season_type)
            if df is None or len(df) == 0:
                continue
            df = df.copy()
            df["season"] = season_label(season)
            frames.append(df)
    if not frames:
        return old, 0

    raw = completed_only(pd.concat(frames, ignore_index=True))
    raw = raw[pd.to_datetime(raw["GAME_DATE"]) < today]
    if raw.empty:
        return old, 0

    new = build_games(raw).reindex(columns=old.columns)
    key = lambda d: d["date"].astype(str) + "|" + d["team"].astype(str)
    new = new[~key(new).isin(set(key(old)))]
    if new.empty:
        return old, 0

    # --- integrity checks before anything is written
    unknown = set(new["team"]) - set(old["team"])
    if unknown:
        raise ValueError(f"unknown team abbreviations from the API: {sorted(unknown)} "
                         "(extend ABBR_FIX in fetch_recent_nba.py)")
    dead = [c for c in old.columns if new[c].isna().all() and old[c].tail(500).notna().any()]
    if dead:
        raise ValueError(f"the API data has no values for columns the model uses: {dead}")
    if key(new).duplicated().any():
        raise ValueError("duplicate (date, team) rows in the new data")

    combined = pd.concat([old, new], ignore_index=True)
    combined["date"] = pd.to_datetime(combined["date"])
    combined = combined.sort_values(["date", "team"]).reset_index(drop=True)
    combined["date"] = combined["date"].dt.strftime("%Y-%m-%d")
    return combined, len(new) // 2


def save_schedule(path, schedule, keep_days=14):
    """Merge a day's games (with tip times) into data/schedule.json, keeping the last `keep_days` days.
    The prediction log itself stays untouched; the page joins the two on date + teams."""
    days = {}
    if os.path.exists(path):
        try:
            days = json.load(open(path)).get("days", {})
        except (ValueError, OSError):
            days = {}
    for day, g in schedule.groupby(schedule["date"].dt.strftime("%Y-%m-%d")):
        days[day] = [{"home": r.home_team, "away": r.away_team,
                      "tip_et": None if pd.isna(r.tip_et) else r.tip_et,
                      "seq": None if pd.isna(r.seq) else int(r.seq)} for r in g.itertuples()]
    kept = {d: days[d] for d in sorted(days)[-keep_days:]}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)), suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump({"days": kept}, f, indent=1)
    os.replace(tmp, path)


def save_atomic(df, path):
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)), suffix=".tmp")
    os.close(fd)
    try:
        df.to_csv(tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


# --------------------------------------------------------------------------- schedule
def _fetch_scoreboard(day):
    if use_cdn():
        from nba_cdn import cdn_scoreboard
        return cdn_scoreboard(day)
    from nba_api.stats.endpoints import scoreboardv2
    from nba_api.stats.static import teams
    sb = scoreboardv2.ScoreboardV2(game_date=pd.Timestamp(day).strftime("%m/%d/%Y"), timeout=60)
    header = sb.get_data_frames()[0]
    abbr = {t["id"]: t["abbreviation"] for t in teams.get_teams()}
    return header, abbr


def parse_tip(text):
    """'8:00 pm ET' -> '20:00'. Anything else ('Final', 'Q2 5:12', None) -> None."""
    m = re.search(r"(\d{1,2}):(\d{2})\s*([ap])\.?m", str(text), re.I)
    if not m:
        return None
    h, mi, ap = int(m.group(1)) % 12, int(m.group(2)), m.group(3).lower()
    return f"{h + (12 if ap == 'p' else 0):02d}:{mi:02d}"


def fetch_schedule(day, scoreboard=_fetch_scoreboard):
    """Games scheduled on `day`: DataFrame(date, home_team, away_team, season, tip_et, seq).

    tip_et is the Eastern tip-off time as 'HH:MM' when the scoreboard shows one, else None.
    seq is the scoreboard's own game order for the day.
    """
    header, abbr = scoreboard(day)
    cols = ["date", "home_team", "away_team", "season", "tip_et", "seq"]
    if header is None or len(header) == 0:
        return pd.DataFrame(columns=cols)
    fix = lambda tid: ABBR_FIX.get(abbr[tid], abbr[tid])
    n = len(header)
    status = list(header["GAME_STATUS_TEXT"]) if "GAME_STATUS_TEXT" in header else [None] * n
    seq = list(header["GAME_SEQUENCE"]) if "GAME_SEQUENCE" in header else [None] * n
    out = pd.DataFrame({
        "date": pd.Timestamp(day).normalize(),
        "home_team": [fix(t) for t in header["HOME_TEAM_ID"]],
        "away_team": [fix(t) for t in header["VISITOR_TEAM_ID"]],
        "tip_et": [parse_tip(s) for s in status],
        "seq": [None if pd.isna(x) else int(x) for x in seq],
    }).drop_duplicates()
    out["season"] = season_label(season_string(pd.Timestamp(day)))
    return out[cols].reset_index(drop=True)
