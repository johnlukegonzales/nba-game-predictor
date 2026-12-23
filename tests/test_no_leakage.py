"""Leakage tests on synthetic data (no real CSV or network needed).

Run:  python tests/test_no_leakage.py     (or pytest, if installed)

The key property: a game's features must be identical whether we compute them
(a) from the full dataset, or (b) from only the games before it, with the game
itself present as an unplayed placeholder. If (a) != (b), either the future is
leaking in or the live path disagrees with training.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from features import build_dataset, clean_games, schedule_to_rows  # noqa: E402
from models import make_logreg  # noqa: E402
from predict import append_to_log, predict_games  # noqa: E402

ELO = {"k": 20.0, "hca": 75.0, "carry": 0.75}


def synthetic_games(n_teams=12, seasons=(2020, 2021, 2022, 2023), days=70, seed=0):
    rng = np.random.default_rng(seed)
    teams = [f"T{i:02d}" for i in range(n_teams)]
    strength = dict(zip(teams, rng.normal(0, 4, n_teams)))
    rows = []
    for s in seasons:
        start = pd.Timestamp(f"{s - 1}-10-20")
        for d in range(days):
            date = start + pd.Timedelta(days=d)
            order = rng.permutation(teams)
            for i in range(0, n_teams - 1, 2):
                if rng.random() < 0.25:        # not every team plays every night
                    continue
                h, a = order[i], order[i + 1]
                mu = strength[h] - strength[a] + 2.5
                mh = 108 + rng.normal(0, 11) + mu / 2
                ma = 108 + rng.normal(0, 11) - mu / 2
                for team, opp, home, pts, opp_pts in ((h, a, 1, mh, ma), (a, h, 0, ma, mh)):
                    rows.append({
                        "date": date, "team": team, "team_opp": opp, "home": home, "season": s,
                        "won": int(pts > opp_pts), "total": round(pts), "total_opp": round(opp_pts),
                        "fg%": 0.46 + 0.002 * (pts - 108) + rng.normal(0, .02),
                        "fg%_opp": 0.46 - 0.002 * (opp_pts - 108) + rng.normal(0, .02),
                        "ortg": pts + rng.normal(0, 3), "drtg": opp_pts + rng.normal(0, 3),
                        "tov%": 13 + rng.normal(0, 2), "pace_x": 98 + rng.normal(0, 3),
                    })
    return pd.DataFrame(rows)


def _feature_rows(ds, date, teams=None):
    g = ds.games[ds.games["date"] == date]
    return g.set_index(["team", "team_opp"]).index, ds.X.loc[g.index].to_numpy()


def test_features_do_not_depend_on_the_game_itself_or_the_future():
    raw = synthetic_games()
    df, stat_cols = clean_games(raw)
    full = build_dataset(df, stat_cols, ELO)

    all_dates = sorted(df["date"].unique())
    rng = np.random.default_rng(1)
    for date in rng.choice(all_dates[200:], size=8, replace=False):
        date = pd.Timestamp(date)
        # (b): history strictly before `date`, plus that date's games as unplayed placeholders
        hist = raw[pd.to_datetime(raw["date"]) < date]
        today = raw[pd.to_datetime(raw["date"]) == date]
        sched = (today[today["home"] == 1][["date", "team", "team_opp", "season"]]
                 .rename(columns={"team": "home_team", "team_opp": "away_team"}))
        combo = pd.concat([hist, schedule_to_rows(sched, hist.columns)], ignore_index=True)
        df_b, _ = clean_games(combo, stat_cols)
        live = build_dataset(df_b, stat_cols, ELO)

        idx_a, Xa = _feature_rows(full, date)
        idx_b, Xb = _feature_rows(live, date)
        order_a, order_b = np.argsort(idx_a.map(str)), np.argsort(idx_b.map(str))
        assert list(idx_a[order_a]) == list(idx_b[order_b]), "different games on this date"
        np.testing.assert_allclose(Xa[order_a], Xb[order_b], equal_nan=True, rtol=1e-9, atol=1e-9,
                                   err_msg=f"features differ on {date.date()}: leak or live/train mismatch")
        assert live.y[live.games["date"] == date].isna().all()


def test_predict_games_end_to_end_and_log_is_append_only(tmp_path=None):
    raw = synthetic_games()
    df, stat_cols = clean_games(raw)
    ds = build_dataset(df, stat_cols, ELO)
    played = ds.y.notna().to_numpy()
    cols = ds.feature_sets["minimal"]
    model = make_logreg(0.1).fit(ds.X.loc[played, cols], ds.y[played].astype(int))
    artifact = {"version": "test", "members": [{"name": "lr", "model": model, "cols": cols}],
                "stat_cols": stat_cols, "elo_params": ELO, "min_games": 10,
                "train_cutoff": str(df["date"].max().date())}

    last = pd.Timestamp(df["date"].max())
    hist = raw[pd.to_datetime(raw["date"]) < last]
    today = raw[pd.to_datetime(raw["date"]) == last]
    sched = (today[today["home"] == 1][["date", "team", "team_opp", "season"]]
             .rename(columns={"team": "home_team", "team_opp": "away_team"}))
    preds = predict_games(artifact, hist, sched)
    assert len(preds) == len(sched) and preds["p_home"].between(0, 1).all()

    # history that includes the scheduled date must be rejected
    try:
        predict_games(artifact, raw, sched)
        raise AssertionError("should have refused leaky history")
    except ValueError:
        pass

    import tempfile
    path = os.path.join(tmp_path or tempfile.mkdtemp(), "log.csv")
    assert append_to_log(path, preds) == len(preds)
    rerun = preds.assign(p_home=0.99)                 # a re-run must not overwrite
    assert append_to_log(path, rerun) == 0
    assert (pd.read_csv(path)["p_home"] != 0.99).all()


if __name__ == "__main__":
    test_features_do_not_depend_on_the_game_itself_or_the_future()
    print("ok: no leakage / live path matches training features")
    test_predict_games_end_to_end_and_log_is_append_only()
    print("ok: predict_games + append-only log")
