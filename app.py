"""NBA Game Predictor: today's picks and the model's live, timestamped track record.

    streamlit run app.py

Reads data/predictions.csv (written by run_daily.py). To read it from somewhere else,
for example the raw GitHub URL of that file, set the PREDICTION_LOG environment variable.
"""
import datetime as dt
import os
from zoneinfo import ZoneInfo

import altair as alt
import pandas as pd
import streamlit as st

from metrics import accuracy_over_time, calibration_table, record_summary

LOG_SOURCE = os.environ.get("PREDICTION_LOG", "data/predictions.csv")

st.set_page_config(page_title="NBA Game Predictor", page_icon="🏀", layout="wide")


@st.cache_data(ttl=600)
def load_log(source):
    log = pd.read_csv(source, dtype={"game_date": str})
    log["p_home"] = pd.to_numeric(log["p_home"], errors="coerce")
    log["home_won"] = pd.to_numeric(log["home_won"], errors="coerce")
    return log.dropna(subset=["p_home"]).sort_values(["game_date", "home_team"]).reset_index(drop=True)


def add_pick_columns(d):
    d = d.copy()
    d["Game"] = d["away_team"] + " @ " + d["home_team"]
    d["Pick"] = d.apply(lambda r: r["home_team"] if r["p_home"] >= 0.5 else r["away_team"], axis=1)
    d["Pick win prob"] = (d[["p_home"]].assign(q=1 - d["p_home"]).max(axis=1) * 100).round(1)
    d["Home win prob"] = (d["p_home"] * 100).round(1)
    return d


PROB_COLUMNS = {
    "Pick win prob": st.column_config.ProgressColumn("Pick win prob", min_value=50, max_value=100, format="%.0f%%"),
    "Home win prob": st.column_config.ProgressColumn("Home win prob", min_value=0, max_value=100, format="%.0f%%"),
}


def result_label(r):
    if pd.isna(r["home_won"]):
        return "pending"
    winner = r["home_team"] if r["home_won"] == 1 else r["away_team"]
    return ("✓ " if winner == r["Pick"] else "✗ ") + winner + " won"


# --------------------------------------------------------------------------- page
st.title("🏀 NBA Game Predictor")

try:
    log = load_log(LOG_SOURCE)
except FileNotFoundError:
    log = pd.DataFrame()
if log.empty:
    st.info(f"No predictions found at `{LOG_SOURCE}` yet. Once the daily job has run, they will appear here.")
    st.stop()

latest = log.iloc[-1]
is_backtest = "backtest" in str(latest["model_version"]).lower()
if is_backtest:
    st.warning("**Demo data.** These are backtest predictions, not live ones. The model had only seen "
               "games before each date, but this is not a timestamped live record.")
st.caption(f"Model `{latest['model_version']}` · trained through {latest['trained_through']} · "
           f"{len(log):,} predictions logged")

tab_today, tab_record, tab_all, tab_about = st.tabs(["Today", "Track record", "All predictions", "About"])

# --------------------------------------------------------------------------- today
with tab_today:
    pending = log[log["home_won"].isna()]
    if not pending.empty:
        day = pending["game_date"].max()
        d = add_pick_columns(pending[pending["game_date"] == day]).sort_values("Pick win prob", ascending=False)
        today_et = dt.datetime.now(ZoneInfo("America/New_York")).date().isoformat()
        st.subheader("Today's games" if day == today_et else f"Upcoming games ({day})")
        st.dataframe(d[["Game", "Pick", "Pick win prob", "Home win prob"]], hide_index=True,
                     width="stretch", column_config=PROB_COLUMNS)
        stale = len(pending) - len(d)
        if stale:
            st.caption(f"{stale} older prediction(s) are still waiting for a result "
                       "(a postponed game, or the daily job hasn't updated them yet).")
    else:
        day = log["game_date"].max()
        d = add_pick_columns(log[log["game_date"] == day])
        d["Result"] = d.apply(result_label, axis=1)
        st.subheader(f"Latest results ({day})")
        st.caption("No games are waiting for a result right now.")
        st.dataframe(d[["Game", "Pick", "Pick win prob", "Result"]], hide_index=True,
                     width="stretch", column_config=PROB_COLUMNS)

# --------------------------------------------------------------------------- record
with tab_record:
    s = record_summary(log)
    if s["n"] == 0:
        st.info("No finished games in the log yet.")
    else:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Games scored", f"{s['n']:,}")
        c2.metric("Accuracy", f"{s['accuracy']:.1%}", help="Share of games where the model's pick won.")
        c3.metric("Always pick home", f"{s['always_home_accuracy']:.1%}",
                  help="What you would score by picking the home team every game, on these same games.")
        c4.metric("Log loss", f"{s['log_loss']:.3f}", help="Lower is better. A model that says 50% every time scores 0.693.")
        c5.metric("Brier score", f"{s['brier']:.3f}", help="Lower is better. Saying 50% every time scores 0.250.")
        st.caption(f"95% interval for accuracy: {s['acc_lo']:.1%} to {s['acc_hi']:.1%}.")
        if s["n"] < 200:
            st.warning(f"Only {s['n']} games scored so far, so accuracy is still noisy. Differences of a few "
                       "points between this and the baseline are not yet meaningful.")

        st.subheader("Accuracy over time")
        over = accuracy_over_time(log)
        line = alt.Chart(over).mark_line().encode(
            x=alt.X("game_date:T", title=None),
            y=alt.Y("accuracy:Q", title="Running accuracy", scale=alt.Scale(domain=[0.4, 0.9]), axis=alt.Axis(format="%")),
            tooltip=[alt.Tooltip("game_date:T"), alt.Tooltip("accuracy:Q", format=".1%"), "games:Q"])
        base = alt.Chart(pd.DataFrame({"y": [s["always_home_accuracy"]]})).mark_rule(strokeDash=[4, 4]).encode(y="y:Q")
        st.altair_chart(line + base, width="stretch")
        st.caption("Dashed line: accuracy of always picking the home team.")

        st.subheader("Calibration")
        cal = calibration_table(log)
        diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[4, 4]).encode(x="x:Q", y="y:Q")
        err = alt.Chart(cal).mark_rule().encode(x="predicted:Q", y="lo:Q", y2="hi:Q")
        pts = alt.Chart(cal).mark_circle().encode(
            x=alt.X("predicted:Q", title="Predicted home win probability", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("actual:Q", title="Actual home win rate", scale=alt.Scale(domain=[0, 1])),
            size=alt.Size("n:Q", legend=None),
            tooltip=["bin", "n", alt.Tooltip("predicted:Q", format=".2f"), alt.Tooltip("actual:Q", format=".2f")])
        st.altair_chart(diag + err + pts, width="stretch")
        st.caption("Points on the dashed line mean the probabilities are trustworthy: games the model calls 70% "
                   "should be won by the home team about 70% of the time. Bars are 95% intervals; "
                   "bigger dots have more games.")

# --------------------------------------------------------------------------- all
with tab_all:
    d = add_pick_columns(log)
    d["Result"] = d.apply(result_label, axis=1)
    teams = sorted(set(log["home_team"]) | set(log["away_team"]))
    pick = st.multiselect("Filter by team", teams)
    if pick:
        d = d[d["home_team"].isin(pick) | d["away_team"].isin(pick)]
    show = d[["game_date", "Game", "Pick", "Pick win prob", "Result"]].sort_values("game_date", ascending=False)
    st.dataframe(show, hide_index=True, width="stretch", column_config=PROB_COLUMNS)
    st.download_button("Download the full log (CSV)", log.to_csv(index=False), "predictions.csv", "text/csv")

# --------------------------------------------------------------------------- about
with tab_about:
    st.markdown(f"""
**What it is.** A model that gives the home team's win probability for each NBA game, using only games played
before it: a tuned Elo rating, opponent-adjusted net rating, rolling team stats, and rest/schedule. It is
retrained monthly on every completed game.

**How the record is kept.** Every morning a job adds the day's predictions to an append-only log, each stamped
with the model version and the date the model was trained through. Existing predictions are never edited; results
are filled in afterwards. That makes the track record on the *Track record* tab genuinely out of sample.

**Honest limits.** The model doesn't know about injuries, lineups, or trades, which is the biggest thing it misses.
Closing betting lines usually beat models like this one, so treat the picks as a baseline, not betting advice.

Current model: `{latest['model_version']}`, trained through {latest['trained_through']}.
""")
