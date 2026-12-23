"""Predict unplayed games and keep an append-only log.

`predict_games` is pure (dataframes in, dataframe out) so it can be tested without
any network access. Fetching the schedule and yesterday's box scores is a separate
step that just produces the two inputs below.
"""
import datetime as dt
import os

import joblib
import numpy as np
import pandas as pd

from absences import report_absences
from features import build_dataset, clean_games, schedule_to_rows

LOG_COLUMNS = ["game_date", "home_team", "away_team", "p_home", "model_version",
               "trained_through", "predicted_at_utc", "home_won"]


def _avg_proba(members, X):
    return sum(m["model"].predict_proba(X[m["cols"]])[:, 1] for m in members) / len(members)


def predict_games(artifact, history, schedule, report=None, player_games=None):
    """history: completed games in the training CSV format (all dates strictly before the schedule).
    schedule: DataFrame with columns date, home_team, away_team, season (one day at a time).
    report / player_games: the injury report (data/injuries.json as a dict) and the player table. They are
    only used when the artifact was trained with injury features (artifact["uses_injuries"]).

    A game uses the injury-aware model only if the report covers BOTH teams. Otherwise it uses the plain
    fallback model and its model_version gets a "+noinj" suffix, so the log shows exactly what was used.
    Returns one row per scheduled game with the home team's win probability.
    """
    schedule = schedule.copy()
    schedule["date"] = pd.to_datetime(schedule["date"])
    hist_dates = pd.to_datetime(history["date"])
    if hist_dates.max() >= schedule["date"].min():
        raise ValueError("history contains games on/after the first scheduled date; "
                         "features would leak. Pass only games before the schedule.")

    live_abs, unmatched = None, []
    if artifact.get("uses_injuries") and report is not None and player_games is not None:
        live_abs, unmatched = report_absences(report, player_games, schedule["date"].min())
        if live_abs.empty:
            live_abs = None
    if unmatched:
        names = ", ".join(f"{p} ({t})" for t, p in unmatched[:8])
        print(f"note: {len(unmatched)} reported player(s) not found on their team's recent roster: {names}")

    full = pd.concat([history, schedule_to_rows(schedule, history.columns)], ignore_index=True)
    df, _ = clean_games(full, artifact["stat_cols"])
    ds = build_dataset(df, artifact["stat_cols"], artifact["elo_params"], artifact["min_games"], absences=live_abs)

    todo = ds.y.isna() & ds.games["date"].isin(schedule["date"])
    g, X = ds.games.loc[todo], ds.X.loc[todo]
    version = np.full(len(g), artifact["version"], dtype=object)
    if artifact.get("uses_injuries"):
        fallback = artifact.get("fallback_members") or artifact["members"]
        p_fb = _avg_proba(fallback, X)
        if live_abs is not None:
            have = set(live_abs["team"])
            ok = (g["team"].isin(have) & g["team_opp"].isin(have)).to_numpy()
            p = np.where(ok, _avg_proba(artifact["members"], X), p_fb)
        else:
            ok, p = np.zeros(len(g), dtype=bool), p_fb
        version = np.where(ok, version, artifact["version"] + "+noinj")
    else:
        p = _avg_proba(artifact["members"], X)

    out = pd.DataFrame({
        "game_date": g["date"].dt.date.astype(str).to_numpy(),
        "home_team": g["team"].to_numpy(),
        "away_team": g["team_opp"].to_numpy(),
        "p_home": np.round(p, 4),
        "model_version": version,
        "trained_through": artifact["train_cutoff"],
        "predicted_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "home_won": pd.NA,
    })
    n_missing = len(schedule) - len(out)
    if n_missing:
        print(f"warning: {n_missing} scheduled game(s) skipped (a team has < {artifact['min_games']} games of history)")
    return out[LOG_COLUMNS]


def append_to_log(log_path, preds):
    """Append new predictions. A game already in the log is never overwritten, so the
    first (pre-tip-off) prediction stands even if the job is re-run."""
    if os.path.exists(log_path):
        old = pd.read_csv(log_path, dtype=str)
        seen = set(zip(old["game_date"], old["home_team"], old["away_team"]))
        preds = preds[[k not in seen for k in zip(preds["game_date"], preds["home_team"], preds["away_team"])]]
        preds.to_csv(log_path, mode="a", header=False, index=False, na_rep="")
    else:
        preds.to_csv(log_path, index=False)
    return len(preds)


def fill_outcomes(log_path, results):
    """results: DataFrame with game_date, home_team, away_team, home_won (0/1).
    Only fills the empty home_won cell; predictions themselves are never touched."""
    log = pd.read_csv(log_path, dtype={"home_won": "object"})
    key = ["game_date", "home_team", "away_team"]
    log["game_date"] = log["game_date"].astype(str)
    res = results.assign(game_date=results["game_date"].astype(str)).set_index(key)["home_won"]
    for i, row in log[log["home_won"].isna()].iterrows():
        k = (row["game_date"], row["home_team"], row["away_team"])
        if k in res.index:
            log.at[i, "home_won"] = int(res.loc[k])
    log.to_csv(log_path, index=False)


if __name__ == "__main__":
    print(__doc__)
    print("Load an artifact with joblib.load('model.joblib'), then call predict_games(artifact, history, schedule).")
