"""Fetch NBA data from the static JSON files on cdn.nba.com (set NBA_SOURCE=cdn to use it).

Why: stats.nba.com silently drops traffic from cloud servers such as GitHub Actions, while the files on
cdn.nba.com are built for public traffic. Everything here produces the SAME raw frames the stats API
gives (LeagueGameLog layout), so the existing, tested builders (build_games, build_player_rows) do the
rest and the CSV format does not change.

Limits: the CDN schedule file only covers the current season, so this is for the daily update, not for
backfilling old seasons (do that on your own computer with the stats API).

Field names follow the schemas in nba_api (live BoxScore, ScheduleLeagueV2). `python verify_cdn.py` checks
them against the real files and against your existing data.
"""
import re
import time

import pandas as pd

SCHEDULE_URL = "https://cdn.nba.com/static/json/staticData/scheduleLeagueV2.json"
BOXSCORE_URL = "https://cdn.nba.com/static/json/liveData/boxscore/boxscore_{game_id}.json"
# cdn.nba.com answers "Access Denied" (403) to plain Python, curl and Chrome-style headers, including from GitHub's
# servers, and answers 200 to this nba_api-style set. This exact set was tested from GitHub Actions (cdn_probe.yml);
# if the CDN starts refusing again, re-run that probe before changing anything.
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:158.0) Gecko/20100101 Firefox/158.0",
           "Referer": "https://www.nba.com/",
           "Accept-Language": "en-US,en;q=0.9",
           "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
           "Cache-Control": "max-age=0",
           "Connection": "keep-alive"}
# game ids: 002 = regular season, 004 = playoffs (001 preseason, 003 all-star, 005 play-in are not in our data)
GAME_PREFIX = {"Regular Season": "002", "Playoffs": "004"}
_BOX = {}                       # game_id -> box score, so teams and players share one request per game


def get_json(url, retries=3, timeout=30):
    import requests
    last = None
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except Exception as e:                                   # network hiccup or a file not published yet
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"could not fetch {url}: {type(last).__name__}: {last}")


# --------------------------------------------------------------------------- schedule
def _team(game, side):
    t = game.get(f"{side}Team")
    if isinstance(t, dict):
        return t
    pre = f"{side}Team_"                                         # flattened layout: homeTeam_teamTricode
    return {k[len(pre):]: v for k, v in game.items() if k.startswith(pre)}


def parse_schedule(js):
    """Returns (season string like '2026-27', DataFrame of games)."""
    root = js.get("leagueSchedule", js)
    games = []
    for gd in root.get("gameDates", []) or []:
        games.extend(gd.get("games", []) or [])
    if not games and isinstance(root.get("games"), list):
        games = root["games"]
    rows = []
    for g in games:
        h, a = _team(g, "home"), _team(g, "away")
        dt_est = str(g.get("gameDateTimeEst") or g.get("gameDateEst") or "")
        rows.append({
            "game_id": str(g["gameId"]),
            "date": str(g.get("gameDateEst") or dt_est)[:10],            # the NBA's own (Eastern) game date
            "tip_et": dt_est[11:16] if len(dt_est) >= 16 else None,
            "status": int(g.get("gameStatus", 0)),                       # 1 scheduled, 2 live, 3 final
            "seq": g.get("gameSequence"),
            "home": h.get("teamTricode"), "away": a.get("teamTricode"),
        })
    if not rows:
        raise ValueError(f"no games found in the schedule file (top-level keys: {list(js)[:6]})")
    return str(root.get("seasonYear", "")), pd.DataFrame(rows)


def _tip_text(hhmm):
    if not hhmm:
        return None
    h, m = int(hhmm[:2]), int(hhmm[3:5])
    return f"{((h + 11) % 12) + 1}:{m:02d} {'am' if h < 12 else 'pm'} ET"


def cdn_scoreboard(day, getter=None):
    """Same shape as the stats-API scoreboard used by update_data.fetch_schedule: (header, team-code map)."""
    _, sched = parse_schedule((getter or get_json)(SCHEDULE_URL))
    s = sched[(sched["date"] == pd.Timestamp(day).strftime("%Y-%m-%d"))
              & sched["game_id"].str.startswith(tuple(GAME_PREFIX.values()))]
    if s.empty:
        return pd.DataFrame(), {}
    header = pd.DataFrame({"HOME_TEAM_ID": s["home"].to_numpy(), "VISITOR_TEAM_ID": s["away"].to_numpy(),
                           "GAME_STATUS_TEXT": [_tip_text(t) for t in s["tip_et"]],
                           "GAME_SEQUENCE": s["seq"].to_numpy()})
    return header, {t: t for t in set(s["home"]) | set(s["away"])}


# --------------------------------------------------------------------------- box scores
def _minutes(iso):
    """'PT25M01.00S' -> 25.02"""
    m = re.match(r"PT(\d+)M([\d.]+)S", str(iso or ""))
    return int(m.group(1)) + float(m.group(2)) / 60 if m else 0.0


def _pct(made, att):
    return round(made / att, 3) if att else 0.0


def box_to_raw(box, date):
    """One finished game -> (team rows, player rows) in LeagueGameLog layout. (None, None) if not final."""
    g = box["game"]
    if int(g.get("gameStatus", 0)) != 3:
        return None, None
    home, away = g["homeTeam"], g["awayTeam"]
    overtimes = max(0, int(g.get("period", 4)) - int(g.get("regulationPeriods", 4)))
    team_rows, player_rows = [], []
    for me, opp, is_home in ((home, away, True), (away, home, False)):
        s, pts, opp_pts = me["statistics"], int(me["score"]), int(opp["score"])
        me_t, opp_t = me["teamTricode"], opp["teamTricode"]
        wl = "W" if pts > opp_pts else "L"
        team_rows.append({
            "GAME_ID": g["gameId"], "GAME_DATE": date, "TEAM_ABBREVIATION": me_t,
            "MATCHUP": f"{me_t} vs. {opp_t}" if is_home else f"{me_t} @ {opp_t}", "WL": wl,
            "MIN": 240 + 25 * overtimes,
            "FGM": s["fieldGoalsMade"], "FGA": s["fieldGoalsAttempted"],
            "FG_PCT": _pct(s["fieldGoalsMade"], s["fieldGoalsAttempted"]),
            "FG3M": s["threePointersMade"], "FG3A": s["threePointersAttempted"],
            "FG3_PCT": _pct(s["threePointersMade"], s["threePointersAttempted"]),
            "FTM": s["freeThrowsMade"], "FTA": s["freeThrowsAttempted"],
            "FT_PCT": _pct(s["freeThrowsMade"], s["freeThrowsAttempted"]),
            "OREB": s["reboundsOffensive"], "DREB": s["reboundsDefensive"],
            "REB": s["reboundsOffensive"] + s["reboundsDefensive"],     # the CDN's own reboundsTotal differs from your CSV
            "AST": s["assists"], "STL": s["steals"], "BLK": s["blocks"],
            "TOV": s.get("turnoversTotal", s["turnovers"]), "PF": s["foulsPersonal"],
            "PTS": pts, "PLUS_MINUS": pts - opp_pts})
        for p in me.get("players", []):
            st = p.get("statistics") or {}
            mins = _minutes(st.get("minutes"))
            if str(p.get("played")) != "1" or mins <= 0:
                continue                                                   # did not play: not in the player table
            name = p.get("name") or f"{p.get('firstName', '')} {p.get('familyName', '')}".strip()
            player_rows.append({
                "GAME_ID": g["gameId"], "GAME_DATE": date, "TEAM_ABBREVIATION": me_t,
                "PLAYER_ID": p["personId"], "PLAYER_NAME": name, "WL": wl, "MIN": round(mins, 2),
                "FGM": st["fieldGoalsMade"], "FGA": st["fieldGoalsAttempted"],
                "FTM": st["freeThrowsMade"], "FTA": st["freeThrowsAttempted"],
                "OREB": st["reboundsOffensive"], "DREB": st["reboundsDefensive"],
                "STL": st["steals"], "AST": st["assists"], "BLK": st["blocks"],
                "TOV": st["turnovers"], "PF": st["foulsPersonal"], "PTS": st["points"]})
    return pd.DataFrame(team_rows), pd.DataFrame(player_rows)


def get_box(game_id, getter=None):
    if game_id not in _BOX:
        _BOX[game_id] = (getter or get_json)(BOXSCORE_URL.format(game_id=game_id))
    return _BOX[game_id]


# --------------------------------------------------------------------------- fetchers (same signature as the stats-API ones)
def _make_fetcher(since, kind, getter=None, pause=0.1):
    state = {}

    def fetcher(season, season_type):
        if "sched" not in state:
            state["season"], state["sched"] = parse_schedule((getter or get_json)(SCHEDULE_URL))
        if season != state["season"]:
            print(f"  note: the CDN schedule only covers {state['season']}; skipping {season}")
            return pd.DataFrame()
        s = state["sched"]
        s = s[(s["status"] == 3) & s["game_id"].str.startswith(GAME_PREFIX[season_type])
              & (pd.to_datetime(s["date"]) >= pd.Timestamp(since))]
        frames = []
        for i, r in enumerate(s.itertuples(), 1):
            if getter is None and (i == 1 or i % 25 == 0 or i == len(s)):
                print(f"  fetching box scores ({kind}): {i} of {len(s)}", flush=True)
            team_raw, player_raw = box_to_raw(get_box(r.game_id, getter), r.date)
            if team_raw is not None:
                frames.append(team_raw if kind == "team" else player_raw)
            time.sleep(pause if getter is None else 0)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return fetcher


def team_fetcher(since, getter=None):
    """Drop-in for fetch_recent_nba.fetch_season, limited to games dated on/after `since`."""
    return _make_fetcher(since, "team", getter)


def player_fetcher(since, getter=None):
    """Drop-in for update_players.fetch_player_season, limited to games dated on/after `since`."""
    return _make_fetcher(since, "player", getter)
