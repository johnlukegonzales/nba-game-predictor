"""Daily job. Run once each morning (US/Eastern), before the day's first tip-off.

    python run_daily.py --csv nba_games_extended.csv --model model.joblib --log predictions.csv

1. Append yesterday's (and any missed) finished games to the CSV.
2. Fill in the actual results of earlier logged predictions.
3. Predict today's games and append them to the log. Existing rows are never changed.

Retraining is separate and should be rare (monthly is plenty):
    python train.py --csv nba_games_extended.csv --out model.joblib
"""
import argparse
import datetime as dt
import json
import os
from zoneinfo import ZoneInfo

import joblib
import pandas as pd

from predict import append_to_log, fill_outcomes, predict_games
from update_data import fetch_schedule, save_atomic, save_schedule, update_games
from update_players import load_player_games


def eastern_today():
    return pd.Timestamp(dt.datetime.now(ZoneInfo("America/New_York")).date())


def main(csv, model, log, today=None, schedule_path="data/schedule.json",
         injuries_path="data/injuries.json", players_path="data/player_games.csv.gz"):
    today = pd.Timestamp(today) if today is not None else eastern_today()
    print("NBA date (US/Eastern):", today.date())

    old = pd.read_csv(csv, index_col=0)
    games, n_new = update_games(old, today)
    if n_new:
        save_atomic(games, csv)
    print(f"added {n_new} finished game(s); data now runs through {games['date'].max()}")

    # results for earlier predictions
    if os.path.exists(log):
        recent = games[games["home"] == 1].tail(600)
        results = pd.DataFrame({"game_date": recent["date"].astype(str), "home_team": recent["team"],
                                "away_team": recent["team_opp"], "home_won": recent["won"].astype(int)})
        fill_outcomes(log, results)

    # today's predictions
    schedule = fetch_schedule(today)
    if schedule.empty:
        print("no games scheduled today")
        return
    save_schedule(schedule_path, schedule)          # tip-off times for the page; the log is never changed
    artifact = joblib.load(model)
    report, players = None, None
    if artifact.get("uses_injuries"):
        if os.path.exists(injuries_path):
            try:
                report = json.load(open(injuries_path))
            except (ValueError, OSError) as e:
                print(f"warning: could not read {injuries_path} ({e}); using the model without injuries")
        if os.path.exists(players_path):
            players = load_player_games(players_path)
        if report is None or players is None:
            print("note: injury report or player table missing, so every game uses the plain fallback model")
    preds = predict_games(artifact, games, schedule, report=report, player_games=players)
    added = append_to_log(log, preds)
    if artifact.get("uses_injuries"):
        n_inj = int((~preds["model_version"].str.endswith("+noinj")).sum())
        print(f"{n_inj} of {len(preds)} game(s) used the injury report")
    print(f"logged {added} new prediction(s) with model {artifact['version']}")
    print(preds[["home_team", "away_team", "p_home"]].to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="nba_games_extended.csv")
    ap.add_argument("--model", default="model.joblib")
    ap.add_argument("--log", default="predictions.csv")
    ap.add_argument("--schedule", default="data/schedule.json")
    ap.add_argument("--injuries", default="data/injuries.json")
    ap.add_argument("--players", default="data/player_games.csv.gz")
    a = ap.parse_args()
    main(a.csv, a.model, a.log, schedule_path=a.schedule, injuries_path=a.injuries, players_path=a.players)
