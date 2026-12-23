"""Tests for the injury-aware pieces (all offline, synthetic data).

Run:  python tests/test_absences.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
from absences import (ABSENCE_COLS, STATUS_WEIGHT, aggregate_absences, compute_absences,  # noqa: E402
                      norm_name, report_absences)
from features import build_dataset, clean_games  # noqa: E402
from models import make_logreg  # noqa: E402
from predict import predict_games  # noqa: E402
from test_no_leakage import ELO, synthetic_games  # noqa: E402

DATES = pd.date_range("2026-11-01", periods=20)


def rows(team, pid, name, idx, gmsc, minutes, dates=DATES):
    return pd.DataFrame({"date": [dates[i] for i in idx], "team": team, "player_id": pid, "player": name,
                         "min": float(minutes), "gmsc": [gmsc(i) for i in idx]})


def fixture():
    star = rows("AAA", 1, "Nikola Jokić", [i for i in range(20) if i not in (12, 13)], lambda i: 10.0 + i, 34)
    bench = rows("AAA", 2, "Bench Guy", [i for i in range(20) if i != 5], lambda i: 2.0, 6)
    traded_a = rows("AAA", 3, "Traded Away", range(0, 10), lambda i: 15.0, 30)
    traded_b = rows("BBB", 3, "Traded Away", range(10, 20), lambda i: 15.0, 30)
    fillers = [rows("AAA", 10 + k, f"Filler {k}", range(20), lambda i: 5.0, 20) for k in range(5)]
    pg = pd.concat([star, bench, traded_a, traded_b] + fillers, ignore_index=True)
    team_games = pd.DataFrame({"date": list(DATES) * 2, "team": ["AAA"] * 20 + ["BBB"] * 20})
    return pg, team_games


def test_absent_star_is_valued_by_his_form_before_the_game():
    pg, tg = fixture()
    absent = compute_absences(pg, tg)
    assert set(absent["player_id"]) == {1}                    # bench (6 min) and the traded player are not counted
    assert list(absent["date"]) == [DATES[12], DATES[13]]
    assert np.allclose(absent["value"], np.mean([10.0 + i for i in range(12)]))      # mean of games 0-11
    agg = aggregate_absences(absent).iloc[0]
    assert agg["team"] == "AAA" and agg["miss_n"] == 1 and np.isclose(agg["miss_sum"], agg["miss_max"])


def test_value_uses_only_games_before_the_absence():
    pg, tg = fixture()
    base = compute_absences(pg, tg)["value"].iloc[0]
    later = pg.copy()
    later.loc[(later["player_id"] == 1) & (later["date"] > DATES[13]), "gmsc"] = 99.0   # games after the absence
    assert np.isclose(compute_absences(later, tg)["value"].iloc[0], base)
    earlier = pg.copy()
    earlier.loc[(earlier["player_id"] == 1) & (earlier["date"] == DATES[11]), "gmsc"] = 99.0
    assert not np.isclose(compute_absences(earlier, tg)["value"].iloc[0], base)           # sanity: it does look back


def test_long_gaps_and_thin_history_are_not_counted():
    dates = pd.date_range("2025-10-01", periods=400)
    tg = pd.DataFrame({"date": dates, "team": "AAA"})
    gone = pd.concat([rows("AAA", 1, "Away A While", list(range(20)) + list(range(300, 320)), lambda i: 20.0, 30, dates)])
    assert compute_absences(gone, tg).empty                                               # 280-game gap: he was elsewhere
    back = rows("AAA", 1, "Hurt A While", list(range(20)) + list(range(120, 140)), lambda i: 20.0, 30, dates)
    assert len(compute_absences(back, tg)) == 100                                         # 100-game injury: counted
    thin = rows("AAA", 2, "New Guy", list(range(5)) + list(range(7, 13)), lambda i: 20.0, 30, dates)
    assert compute_absences(thin, tg).empty                                               # only 5 games of form before the gap


def test_report_matching_weights_and_unknowns():
    pg, _ = fixture()
    asof = DATES[-1] + pd.Timedelta(days=1)
    iso = asof.strftime("%Y-%m-%d")
    report = {"teams": [
        {"date": iso, "team": "AAA", "pending": False, "players": [
            {"player": "Nikola Jokic", "status": "Out", "reason": "knee"},          # accent differs from the roster
            {"player": "Bench Guy", "status": "Out", "reason": "rest"},             # bench: ignored
            {"player": "Filler 0", "status": "Questionable", "reason": "ankle"},    # half weight
            {"player": "Rookie Unknown", "status": "Out", "reason": "rest"}]},     # not on the roster
        {"date": iso, "team": "BBB", "pending": True, "players": []},                # not filed: no information
        {"date": iso, "team": "CCC", "pending": False, "players": []},               # filed, nobody out: zeros
        {"date": "2020-01-01", "team": "DDD", "pending": False, "players": []}]}     # other day: ignored
    out, unmatched = report_absences(report, pg, asof)
    assert set(out["team"]) == {"AAA", "CCC"}
    star_form = pg[pg["player_id"] == 1].sort_values("date").tail(15)["gmsc"].mean()
    a = out[out["team"] == "AAA"].iloc[0]
    assert np.isclose(a["miss_sum"], star_form + STATUS_WEIGHT["Questionable"] * 5.0)
    assert np.isclose(a["miss_max"], star_form) and np.isclose(a["miss_n"], 1.5)
    assert unmatched == [("AAA", "Rookie Unknown")]
    c = out[out["team"] == "CCC"].iloc[0]
    assert (c[ABSENCE_COLS] == 0).all()
    assert norm_name("Michael Porter Jr.") == norm_name("michael porter") == "michaelporter"


def synthetic_setup(seed=3):
    raw = synthetic_games(seasons=(2021, 2022, 2023, 2024), days=60, seed=seed)
    df, stat_cols = clean_games(raw)
    rng = np.random.default_rng(seed)
    tg = df[["date", "team"]].drop_duplicates().reset_index(drop=True)
    ab = tg.sample(frac=0.3, random_state=seed).copy()
    ab["miss_sum"] = rng.uniform(5, 40, len(ab))
    ab["miss_max"] = ab["miss_sum"] * 0.6
    ab["miss_n"] = rng.integers(1, 3, len(ab)).astype(float)
    return raw, df, stat_cols, ab


def test_dataset_baseline_unchanged_and_inj_sets_added():
    _, df, stat_cols, ab = synthetic_setup()
    plain = build_dataset(df, stat_cols, ELO)
    inj = build_dataset(df, stat_cols, ELO, absences=ab)
    pd.testing.assert_frame_equal(plain.X, inj.X[plain.X.columns])                       # baseline columns identical
    assert plain.feature_sets == {k: v for k, v in inj.feature_sets.items() if not k.endswith("_inj")}
    extra = ["diff_miss_sum", "diff_miss_max", "diff_miss_n", "miss_sum_h", "miss_sum_a"]
    assert inj.feature_sets["core_inj"] == inj.feature_sets["core"] + extra and not set(extra) & set(plain.X.columns)
    # a known game: the diff is home minus away, and teams without a row count as zero
    look = ab.set_index(["date", "team"])["miss_sum"]
    for i in inj.games.index[:400]:
        gm = inj.games.loc[i]
        h, a = look.get((gm["date"], gm["team"]), 0.0), look.get((gm["date"], gm["team_opp"]), 0.0)
        assert np.isclose(inj.X.loc[i, "diff_miss_sum"], h - a) and np.isclose(inj.X.loc[i, "miss_sum_h"], h)


def test_predict_uses_injury_model_only_when_both_teams_are_reported():
    raw, df, stat_cols, ab = synthetic_setup()
    ds = build_dataset(df, stat_cols, ELO, absences=ab)
    played = ds.y.notna().to_numpy()
    mk = lambda cols, C: [{"name": "m", "cols": cols, "model": make_logreg(C).fit(ds.X.loc[played, cols], ds.y[played].astype(int))}]
    artifact = {"version": "v1-inj", "members": mk(ds.feature_sets["minimal_inj"], 0.1),
                "fallback_members": mk(ds.feature_sets["minimal"], 0.1), "uses_injuries": True,
                "stat_cols": stat_cols, "elo_params": ELO, "min_games": 10, "train_cutoff": "x"}
    last = pd.Timestamp(df["date"].max())
    hist = raw[pd.to_datetime(raw["date"]) < last]
    today = raw[pd.to_datetime(raw["date"]) == last]
    sched = (today[today["home"] == 1][["date", "team", "team_opp", "season"]]
             .rename(columns={"team": "home_team", "team_opp": "away_team"}).reset_index(drop=True))
    assert len(sched) >= 2

    # a roster for every team (8 rotation players each) so reported names can be matched
    teams = sorted(set(df["team"]))
    tg = df[["date", "team"]].drop_duplicates()
    pg = pd.concat([pd.DataFrame({"date": tg["date"], "team": t, "player_id": ti * 10 + k, "player": f"{t} Player{k}",
                                  "min": 25.0, "gmsc": 8.0 + k}) for ti, t in enumerate(teams) for k in range(8)])
    pg = pg[pg["date"] < last]
    iso = last.strftime("%Y-%m-%d")
    first = sched.iloc[0]
    report = {"teams": [{"date": iso, "team": t, "pending": False,
                         "players": [{"player": f"{t} Player7", "status": "Out", "reason": "rest"}]}
                        for t in (first["home_team"], first["away_team"])]}

    preds = predict_games(artifact, hist, sched, report=report, player_games=pg)
    by_game = preds.set_index(["home_team", "away_team"])["model_version"]
    assert by_game[(first["home_team"], first["away_team"])] == "v1-inj"                 # both teams reported
    assert all(v == "v1-inj+noinj" for k, v in by_game.items() if k != (first["home_team"], first["away_team"]))

    none = predict_games(artifact, hist, sched, report=None, player_games=pg)             # no report at all
    assert (none["model_version"] == "v1-inj+noinj").all()
    plain = {**artifact, "uses_injuries": False, "members": artifact["fallback_members"]}
    same = predict_games(plain, hist, sched, report=report, player_games=pg)             # artifact without injury features
    assert (same["model_version"] == "v1-inj").all() and np.allclose(same["p_home"], none["p_home"])


def test_run_daily_end_to_end_offline():
    import json
    import tempfile
    import joblib
    import run_daily
    from update_players import save_player_games

    raw, df, stat_cols, ab_ = synthetic_setup()
    ds = build_dataset(df, stat_cols, ELO, absences=ab_)
    played = ds.y.notna().to_numpy()
    mk = lambda cols: [{"name": "m", "cols": cols, "model": make_logreg(0.1).fit(ds.X.loc[played, cols], ds.y[played].astype(int))}]
    artifact = {"version": "vT-inj", "members": mk(ds.feature_sets["minimal_inj"]), "fallback_members": mk(ds.feature_sets["minimal"]),
                "uses_injuries": True, "stat_cols": stat_cols, "elo_params": ELO, "min_games": 10, "train_cutoff": "x"}
    last = pd.Timestamp(df["date"].max())
    d = tempfile.mkdtemp()
    hist = raw[pd.to_datetime(raw["date"]) < last]
    hist.to_csv(os.path.join(d, "games.csv"))
    joblib.dump(artifact, os.path.join(d, "model.joblib"))
    today = raw[(pd.to_datetime(raw["date"]) == last) & (raw["home"] == 1)]
    sched = (today[["date", "team", "team_opp", "season"]].rename(columns={"team": "home_team", "team_opp": "away_team"})
             .reset_index(drop=True).assign(tip_et=["19:00", "20:00", "22:30", None, None, None][:len(today)] + [None] * max(0, len(today) - 6),
                                            seq=range(1, len(today) + 1)))
    teams = sorted(set(df["team"])); tg = df[["date", "team"]].drop_duplicates()
    pg = pd.concat([pd.DataFrame({"date": tg["date"].dt.strftime("%Y-%m-%d"), "team": t, "player_id": i * 10 + k,
                                  "player": f"{t} Player{k}", "min": 25.0, "gmsc": 8.0 + k})
                    for i, t in enumerate(teams) for k in range(8)])
    pg = pg[pg["date"] < last.strftime("%Y-%m-%d")]
    save_player_games(pg, os.path.join(d, "players.csv.gz"))
    first = sched.iloc[0]
    iso = last.strftime("%Y-%m-%d")
    json.dump({"teams": [{"date": iso, "team": t, "pending": False, "players": []} for t in (first["home_team"], first["away_team"])]},
              open(os.path.join(d, "inj.json"), "w"))

    run_daily.update_games = lambda old, today: (old, 0)          # no network in tests
    run_daily.fetch_schedule = lambda today: sched
    paths = dict(schedule_path=os.path.join(d, "sched.json"), injuries_path=os.path.join(d, "inj.json"),
                 players_path=os.path.join(d, "players.csv.gz"))
    run_daily.main(os.path.join(d, "games.csv"), os.path.join(d, "model.joblib"), os.path.join(d, "log.csv"), today=last, **paths)

    log = pd.read_csv(os.path.join(d, "log.csv"))
    assert len(log) == len(sched) and log["p_home"].between(0, 1).all()
    ver = log.set_index(["home_team", "away_team"])["model_version"]
    assert ver[(first["home_team"], first["away_team"])] == "vT-inj"
    assert all(v == "vT-inj+noinj" for k, v in ver.items() if k != (first["home_team"], first["away_team"]))
    assert json.load(open(paths["schedule_path"]))["days"][iso][0]["tip_et"] == "19:00"
    # a second run changes nothing in the log (append-only)
    before = open(os.path.join(d, "log.csv")).read()
    run_daily.main(os.path.join(d, "games.csv"), os.path.join(d, "model.joblib"), os.path.join(d, "log.csv"), today=last, **paths)
    assert open(os.path.join(d, "log.csv")).read() == before


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok:", name)
