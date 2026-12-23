"""Leak-free feature pipeline for the NBA game predictor.

Refactored from the v4 notebook. Two changes make it usable for live prediction:

1. No notebook globals: everything a function needs is passed in.
2. Unplayed games are first-class. A scheduled game is a pair of rows (home/away)
   whose outcome and box-score columns are NaN. Every feature for such a row is
   built only from earlier games, exactly as for a historical game, so the same
   code path serves training and "today's games".

Rule that keeps this honest: a game's features may only use games with an
earlier date. tests/test_no_leakage.py checks this directly.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from absences import ABSENCE_COLS

BASE_COLS = ["date", "team", "team_opp", "home", "season", "won", "total", "total_opp"]
NON_STAT = {"season", "home", "home_opp", "won"}
WINDOWS = (5, 10, 20)
SCHED_COLS = ["rest_days", "back_to_back", "games_last7", "season_win_pct",
              "season_games", "elo", "elo_fast"]
CTX_COLS = ["rest_days", "back_to_back", "games_last7", "elo"]
CORE_STATS = {"total", "total_opp", "won", "fg%", "fg%_opp", "3p%", "3p%_opp", "ts%", "ts%_opp",
              "efg%", "efg%_opp", "tov%", "tov%_opp", "orb%", "orb%_opp", "drb%", "drb%_opp",
              "ftr", "ftr_opp", "3par", "3par_opp", "ortg", "drtg", "margin", "adjm", "sos"}


# --------------------------------------------------------------------------- cleaning
def clean_games(df, stat_cols=None):
    """Sort, drop junk columns, and decide which columns count as team stats.

    Training: call with stat_cols=None, it infers them and returns the list.
    Live: pass the stat_cols saved with the model so columns line up exactly.
    `won` stays float so scheduled games can hold NaN.
    """
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "team"]).reset_index(drop=True)
    df = df.drop(columns=[c for c in ("mp.1", "mp_opp.1", "index_opp") if c in df.columns])
    df["won"] = df["won"].astype(float)

    if stat_cols is None:
        null_frac = df.isna().mean()
        df = df.drop(columns=null_frac[null_frac > 0.3].index)
        stat_cols = [c for c in df.select_dtypes("number").columns
                     if c not in NON_STAT and df[c].nunique() > 1]
        stat_cols.append("won")
    else:
        missing = (set(stat_cols) | set(BASE_COLS)) - set(df.columns)
        if missing:
            raise KeyError(f"data is missing columns the model was trained on: {sorted(missing)}")
        keep = set(BASE_COLS) | set(stat_cols)
        df = df[[c for c in df.columns if c in keep]]
    return df, stat_cols


def schedule_to_rows(schedule, columns):
    """Turn a schedule (date, home_team, away_team, season) into two unplayed rows per game."""
    rows = []
    for r in schedule.itertuples():
        for team, opp, home in ((r.home_team, r.away_team, 1), (r.away_team, r.home_team, 0)):
            rows.append({"date": pd.Timestamp(r.date), "team": team, "team_opp": opp,
                         "home": home, "season": r.season})
    return pd.DataFrame(rows).reindex(columns=list(columns))


# --------------------------------------------------------------------------- Elo
def run_elo(df, k=20, hca=100, carry=0.75, base=1500):
    """Pre-game Elo for every (date, team), including unplayed games.

    Returns (pre, log): `pre[(date, team)]` is the rating going into that game;
    `log` has one row per *played* game with the model's home win probability
    (used to tune k / hca / carry). Unplayed games get a rating but don't update it.
    """
    games = df[df["home"] == 1].sort_values("date")
    ratings, pre, rows, last_season = {}, {}, [], None
    for r in games.itertuples():
        if r.season != last_season:
            for t in ratings:
                ratings[t] = carry * ratings[t] + (1 - carry) * base
            last_season = r.season
        h, a = r.team, r.team_opp
        eh, ea = ratings.get(h, base), ratings.get(a, base)
        pre[(r.date, h)], pre[(r.date, a)] = eh, ea
        if pd.isna(r.won):          # scheduled game: rate it, don't update
            continue
        gap = eh + hca - ea
        exp_h = 1 / (1 + 10 ** (-gap / 400))
        rows.append((r.season, exp_h, int(r.won)))
        mov = abs(r.total - r.total_opp)
        gap_winner = gap if r.won == 1 else -gap
        mult = ((mov + 3) ** 0.8) / (7.5 + 0.006 * gap_winner)
        delta = k * mult * (r.won - exp_h)
        ratings[h], ratings[a] = eh + delta, ea - delta
    return pre, pd.DataFrame(rows, columns=["season", "p_home", "won"])


def elo_series(df, pre):
    return pd.Series([pre.get(key) for key in zip(df["date"], df["team"])], index=df.index)


# --------------------------------------------------------------------------- team-level features
def add_schedule_features(df):
    out = pd.DataFrame(index=df.index)
    out["rest_days"] = df.groupby("team")["date"].diff().dt.days.clip(upper=7)
    out["back_to_back"] = (out["rest_days"] == 1).astype(float).where(out["rest_days"].notna())

    g7 = pd.Series(index=df.index, dtype=float)
    for _, sub in df.groupby("team"):
        counts = pd.Series(1.0, index=sub["date"].values).rolling("7D").sum() - 1
        g7.loc[sub.index] = counts.values
    out["games_last7"] = g7

    grp = df.groupby(["team", "season"])
    out["season_win_pct"] = grp["won"].transform(lambda s: s.shift(1).expanding().mean())
    out["season_games"] = grp.cumcount()
    out["career_g"] = df.groupby("team").cumcount()
    return out


def add_rolling_features(df, stat_cols, windows=WINDOWS):
    g = df.groupby("team")[stat_cols]
    parts = []
    for w in windows:
        r = g.transform(lambda x: x.rolling(w, min_periods=max(3, w // 2)).mean().shift(1))
        r.columns = [f"{c}_r{w}" for c in stat_cols]
        parts.append(r)
    e = g.transform(lambda x: x.ewm(span=10, min_periods=3).mean().shift(1))
    e.columns = [f"{c}_ewm10" for c in stat_cols]
    parts.append(e)
    return pd.concat(parts, axis=1)


def add_net_rating_features(df):
    margin = (df["total"] - df["total_opp"]).astype(float)
    rating_pre = margin.groupby(df["team"]).transform(
        lambda s: s.ewm(span=20, min_periods=5).mean().shift(1))
    lookup = pd.Series(rating_pre.to_numpy(),
                       index=pd.MultiIndex.from_arrays([df["date"], df["team"]]))
    opp_rating = pd.Series(
        lookup.reindex(pd.MultiIndex.from_arrays([df["date"], df["team_opp"]])).to_numpy(),
        index=df.index)

    tmp = pd.DataFrame({"team": df["team"], "margin": margin,
                        "adjm": margin + opp_rating, "sos": opp_rating})
    gg = tmp.groupby("team")
    roll = lambda col, w: gg[col].transform(
        lambda s: s.rolling(w, min_periods=max(3, w // 2)).mean().shift(1))
    out = pd.DataFrame(index=df.index)
    out["margin_r10"] = roll("margin", 10)
    out["margin_r20"] = roll("margin", 20)
    out["adjm_r10"] = roll("adjm", 10)
    out["adjm_r20"] = roll("adjm", 20)
    out["adjm_ewm20"] = gg["adjm"].transform(
        lambda s: s.ewm(span=20, min_periods=5).mean().shift(1))
    out["sos_r20"] = roll("sos", 20)
    return out


# --------------------------------------------------------------------------- game-level matrix
@dataclass
class Dataset:
    games: pd.DataFrame      # one row per game (home perspective); `won` is NaN if unplayed
    X: pd.DataFrame          # model inputs, aligned with games
    y: pd.Series             # 1 = home team won, NaN if unplayed
    feature_sets: dict       # name -> list of X columns


def build_dataset(df, stat_cols, elo_params, min_games=10, absences=None):
    """df must already be passed through clean_games (it may include unplayed rows).

    elo_params: dict with k, hca, carry.
    absences: optional DataFrame(date, team, miss_sum, miss_max, miss_n). When given, extra `*_inj`
    feature sets are added; the baseline feature sets are exactly what they were without it. Team-games
    with no row get 0 (callers that need to know "unknown" must track that themselves).
    """
    k, hca, carry = elo_params["k"], elo_params["hca"], elo_params["carry"]
    pre_main, _ = run_elo(df, k, hca, carry)
    pre_fast, _ = run_elo(df, 2 * k, hca, carry)

    rolling = add_rolling_features(df, stat_cols)
    net = add_net_rating_features(df)
    team_feats = pd.concat([
        df[["date", "team", "team_opp", "home", "season", "won"]],
        elo_series(df, pre_main).rename("elo"),
        elo_series(df, pre_fast).rename("elo_fast"),
        add_schedule_features(df),
        net,
        rolling,
    ], axis=1)

    abs_cols = []
    if absences is not None:
        a = absences[["date", "team"] + ABSENCE_COLS].copy()
        a["date"] = pd.to_datetime(a["date"])
        team_feats = team_feats.merge(a, on=["date", "team"], how="left", validate="many_to_one")
        team_feats[ABSENCE_COLS] = team_feats[ABSENCE_COLS].fillna(0.0)
        abs_cols = list(ABSENCE_COLS)

    roll_cols = list(rolling.columns) + list(net.columns)
    side_cols = SCHED_COLS + ["career_g"] + roll_cols + abs_cols

    home_df = team_feats[team_feats["home"] == 1]
    away_df = (team_feats[team_feats["home"] == 0][["date", "team"] + side_cols]
               .rename(columns={"team": "team_opp"}))
    games = home_df.merge(away_df, on=["date", "team_opp"], suffixes=("_h", "_a"),
                          validate="one_to_one")
    games = games[(games["career_g_h"] >= min_games) & (games["career_g_a"] >= min_games)]
    games = games.sort_values("date").reset_index(drop=True)

    feat_base = roll_cols + SCHED_COLS
    H = games[[c + "_h" for c in feat_base]].to_numpy()
    A = games[[c + "_a" for c in feat_base]].to_numpy()
    diff = pd.DataFrame(H - A, columns=["diff_" + c for c in feat_base])
    ctx = pd.concat([games[[c + "_h" for c in CTX_COLS]],
                     games[[c + "_a" for c in CTX_COLS]]], axis=1)
    base_X = pd.concat([diff, ctx], axis=1)
    abs_X = pd.DataFrame(index=base_X.index)
    if abs_cols:
        h = games[[c + "_h" for c in abs_cols]].to_numpy()
        a_ = games[[c + "_a" for c in abs_cols]].to_numpy()
        abs_X = pd.concat([pd.DataFrame(h - a_, columns=["diff_" + c for c in abs_cols]),
                           games[["miss_sum_h", "miss_sum_a"]].reset_index(drop=True)], axis=1)
    X = pd.concat([base_X, abs_X], axis=1)
    y = games["won"]

    core_roll = [c for c in roll_cols if c.rsplit("_", 1)[0] in CORE_STATS]
    sched_diff = ["diff_" + c for c in SCHED_COLS]
    ctx_names = list(ctx.columns)
    feature_sets = {
        "full": list(base_X.columns),
        "core": ["diff_" + c for c in core_roll] + sched_diff + ctx_names,
        "minimal": ["diff_elo", "diff_elo_fast", "diff_adjm_r10", "diff_adjm_r20",
                    "diff_adjm_ewm20", "diff_margin_r20", "diff_sos_r20",
                    "diff_season_win_pct"] + ctx_names,
    }
    if abs_cols:
        for name in ("full", "core", "minimal"):
            feature_sets[name + "_inj"] = feature_sets[name] + list(abs_X.columns)
    return Dataset(games, X, y, feature_sets)
