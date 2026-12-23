"""Tests for metrics.py and the Streamlit app, run headless with Streamlit's AppTest.

Run:  python tests/test_app.py
"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
from metrics import accuracy_over_time, calibration_table, record_summary, wilson_interval  # noqa: E402


def small_log():
    return pd.DataFrame({
        "game_date": ["2026-12-18", "2026-12-18", "2026-12-19", "2026-12-19"],
        "home_team": ["BOS", "LAL", "NYK", "BRK"], "away_team": ["MIA", "PHO", "CHO", "DEN"],
        "p_home": [0.8, 0.6, 0.3, 0.55], "model_version": "v1", "trained_through": "2026-06-13",
        "predicted_at_utc": "x", "home_won": [1, 0, 0, 1]})


def test_wilson_interval():
    lo, hi = wilson_interval(50, 100)
    assert abs(lo - 0.404) < 0.001 and abs(hi - 0.596) < 0.001
    assert all(np.isnan(wilson_interval(0, 0)))
    lo, hi = wilson_interval(3, 3)
    assert 0 < lo < 1 and hi == 1.0               # small n stays inside [0, 1]


def test_record_summary_matches_hand_calculation():
    s = record_summary(small_log())
    assert s["n"] == 4 and s["correct"] == 3 and s["accuracy"] == 0.75
    assert s["always_home_accuracy"] == 0.5
    assert abs(s["brier"] - 0.173125) < 1e-9
    assert abs(s["log_loss"] - 0.523485) < 1e-5


def test_unplayed_games_are_ignored():
    log = small_log()
    log.loc[3, "home_won"] = np.nan
    s = record_summary(log)
    assert s["n"] == 3 and s["correct"] == 2
    assert record_summary(log.assign(home_won=np.nan)) == {"n": 0}


def test_calibration_and_accuracy_over_time():
    cal = calibration_table(small_log())
    assert cal["n"].sum() == 4 and cal["lo"].between(0, 1).all() and cal["hi"].between(0, 1).all()
    over = accuracy_over_time(small_log())
    assert list(over["games"]) == [2, 4] and abs(over["accuracy"].iloc[-1] - 0.75) < 1e-9


def run_app(csv_path):
    from streamlit.testing.v1 import AppTest
    import streamlit as st
    st.cache_data.clear()
    os.environ["PREDICTION_LOG"] = csv_path
    at = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=30)
    at.run()
    return at


def test_app_renders_with_results_and_pending_games():
    log = small_log()
    pending = pd.DataFrame({"game_date": "2026-12-20", "home_team": ["BOS", "GSW"], "away_team": ["NYK", "SAC"],
                            "p_home": [0.71, 0.44], "model_version": "v1", "trained_through": "2026-06-13",
                            "predicted_at_utc": "x", "home_won": np.nan})
    path = os.path.join(tempfile.mkdtemp(), "log.csv")
    pd.concat([log, pending]).to_csv(path, index=False)
    at = run_app(path)
    assert not at.exception, at.exception
    assert [t.label for t in at.tabs] == ["Today", "Track record", "All predictions", "About"]
    labels = {m.label: m.value for m in at.metric}
    assert labels["Games scored"] == "4" and labels["Accuracy"] == "75.0%"
    today_df = at.tabs[0].dataframe[0].value
    assert set(today_df["Game"]) == {"NYK @ BOS", "SAC @ GSW"}
    assert dict(zip(today_df["Game"], today_df["Pick"])) == {"NYK @ BOS": "BOS", "SAC @ GSW": "SAC"}
    assert not at.warning or all("Demo data" not in w.value for w in at.warning)   # live data: no demo banner


def test_app_shows_latest_results_when_nothing_pending():
    path = os.path.join(tempfile.mkdtemp(), "log.csv")
    small_log().to_csv(path, index=False)
    at = run_app(path)
    assert not at.exception, at.exception
    df = at.tabs[0].dataframe[0].value
    # 12-19: NYK(0.30) vs CHO: pick CHO, away won -> correct;  BRK(0.55) vs DEN: pick BRK, home won -> correct
    assert set(df["Result"]) == {"✓ CHO won", "✓ BRK won"}


def test_app_handles_missing_and_demo_data():
    at = run_app("/nonexistent/predictions.csv")
    assert not at.exception, at.exception
    assert any("No predictions found" in i.value for i in at.info)
    demo = os.path.join(ROOT, "data", "sample_backtest.csv")
    if os.path.exists(demo):
        at = run_app(demo)
        assert not at.exception, at.exception
        assert any("Demo data" in w.value for w in at.warning)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok:", name)
