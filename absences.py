"""'Talent missing' features: how much rotation talent a team is without in a game.

Training side (history): a player is *absent* from a team's game when he played for that team both
before and after the game (so traded or retired players are not counted) but has no box-score row
in it. His value is his form going in: the average Game Score of his last FORM_GAMES games for the
team before the game. Only rotation players (average minutes >= MIN_MINUTES) count.

Live side: the same quantity is built from the official injury report. A player listed Out counts in
full, Doubtful 0.9, Questionable 0.5 (STATUS_WEIGHT), using the same form number.

Important property: the value for a game uses only that player's games BEFORE the game. Which players
are absent is decided with hindsight (did he play?), which is the stand-in for "listed out on the report".
"""
import re
import unicodedata

import numpy as np
import pandas as pd

FORM_GAMES = 15
MIN_FORM_GAMES = 8
MIN_MINUTES = 12.0
MAX_GAP = 120                       # team games; a longer gap means he was probably on another team
STATUS_WEIGHT = {"Out": 1.0, "Doubtful": 0.9, "Questionable": 0.5, "Probable": 0.1}
ABSENCE_COLS = ["miss_sum", "miss_max", "miss_n"]
ROSTER_LOOKBACK_DAYS = 400          # long enough to catch a star who has been hurt since last season
_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


def norm_name(s):
    """'Nikola Jokić' / 'Nikola Jokic' / 'Michael Porter Jr.' -> comparable keys."""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    toks = [re.sub(r"[^a-z0-9]", "", t) for t in s.split()]
    return "".join(t for t in toks if t and t not in _SUFFIXES)


def compute_absences(player_games, team_games):
    """One row per (game, absent rotation player): date, team, player_id, value, avg_min.

    player_games: date, team, player_id, min, gmsc (one row per player who played).
    team_games:   date, team (one row per team game, from the team-level data).
    """
    cols = ["date", "team", "player_id", "value", "avg_min"]
    pg = player_games.copy()
    pg["date"] = pd.to_datetime(pg["date"])
    tg = team_games[["date", "team"]].drop_duplicates().copy()
    tg["date"] = pd.to_datetime(tg["date"])
    sched_by_team = {t: np.sort(g["date"].to_numpy()) for t, g in tg.groupby("team")}

    dates_l, meta = [], []
    for (team, pid), g in pg.sort_values("date").groupby(["team", "player_id"]):
        sched = sched_by_team.get(team)
        if sched is None or len(g) < MIN_FORM_GAMES:
            continue
        dates = g["date"].to_numpy()
        pos = np.searchsorted(sched, dates)
        ok = (pos < len(sched)) & (sched[np.minimum(pos, len(sched) - 1)] == dates)
        if ok.sum() < MIN_FORM_GAMES:
            continue
        pos = pos[ok]
        form = pd.Series(g["gmsc"].to_numpy()[ok]).rolling(FORM_GAMES, min_periods=MIN_FORM_GAMES).mean().to_numpy()
        mins = pd.Series(g["min"].to_numpy()[ok]).rolling(FORM_GAMES, min_periods=MIN_FORM_GAMES).mean().to_numpy()
        gaps = np.diff(pos)
        for i in np.nonzero((gaps > 1) & (gaps <= MAX_GAP))[0]:
            if np.isnan(form[i]) or mins[i] < MIN_MINUTES:
                continue
            miss = sched[pos[i] + 1:pos[i + 1]]
            dates_l.append(miss)
            meta.append((team, pid, max(float(form[i]), 0.0), float(mins[i]), len(miss)))
    if not dates_l:
        return pd.DataFrame(columns=cols)
    n = [m[4] for m in meta]
    return pd.DataFrame({
        "date": np.concatenate(dates_l),
        "team": np.repeat([m[0] for m in meta], n),
        "player_id": np.repeat([m[1] for m in meta], n),
        "value": np.repeat([m[2] for m in meta], n),
        "avg_min": np.repeat([m[3] for m in meta], n),
    })


def aggregate_absences(absent):
    """Per (date, team): miss_sum (total talent missing), miss_max (best player missing), miss_n (how many)."""
    if absent is None or len(absent) == 0:
        return pd.DataFrame(columns=["date", "team"] + ABSENCE_COLS)
    return (absent.groupby(["date", "team"])
            .agg(miss_sum=("value", "sum"), miss_max=("value", "max"), miss_n=("value", "size"))
            .reset_index())


def report_absences(report, player_games, asof, weights=STATUS_WEIGHT):
    """Live version from the injury report (data/injuries.json as a dict) for games on `asof`.

    Returns (rows, unmatched). `rows` has one row per team whose report is available: date, team and
    the ABSENCE_COLS. A team that is missing from the report, or whose report is not filed yet, gets
    NO row, so callers know the injury information for it is unknown (not "nobody is out").
    `unmatched` lists reported players we could not find on the team's recent roster.
    """
    asof = pd.Timestamp(asof).normalize()
    iso = asof.strftime("%Y-%m-%d")
    pg = player_games.copy()
    pg["date"] = pd.to_datetime(pg["date"])
    recent = pg[(pg["date"] < asof) & (pg["date"] >= asof - pd.Timedelta(days=ROSTER_LOOKBACK_DAYS))]

    rows, unmatched = [], []
    for entry in report.get("teams", []):
        if entry.get("date") != iso or (entry.get("pending") and not entry.get("players")):
            continue
        team = entry["team"]
        roster = {}
        for _, g in recent[recent["team"] == team].sort_values("date").groupby("player_id"):
            tail = g.tail(FORM_GAMES)
            roster[norm_name(g["player"].iloc[-1])] = (len(tail), float(tail["gmsc"].mean()), float(tail["min"].mean()))
        counted = []                                           # (weight, weight * form)
        for p in entry.get("players", []):
            w = weights.get(p.get("status"))
            if w is None:
                continue
            r = roster.get(norm_name(p["player"]))
            if r is None:
                unmatched.append((team, p["player"]))
                continue
            n, form, avg_min = r
            if n < MIN_FORM_GAMES or avg_min < MIN_MINUTES:
                continue                                       # bench player: same rule as training
            counted.append((w, w * max(form, 0.0)))
        rows.append({"date": asof, "team": team, "miss_sum": sum(v for _, v in counted),
                     "miss_max": max((v for _, v in counted), default=0.0),
                     "miss_n": float(sum(w for w, _ in counted))})
    return pd.DataFrame(rows, columns=["date", "team"] + ABSENCE_COLS), unmatched
