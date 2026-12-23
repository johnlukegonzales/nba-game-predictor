"""Scoring helpers for the prediction log (kept out of app.py so they can be tested)."""
import numpy as np
import pandas as pd

EPS = 1e-15
CAL_BINS = [0.0, 0.35, 0.45, 0.55, 0.65, 0.75, 1.0]


def wilson_interval(k, n, z=1.96):
    """95% interval for a proportion k/n. Behaves sensibly for small n."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def resolved(log):
    """Rows whose game has been played (home_won filled), with clean numeric types."""
    d = log.dropna(subset=["home_won", "p_home"]).copy()
    d["home_won"] = d["home_won"].astype(int)
    d["p_home"] = d["p_home"].astype(float)
    return d


def record_summary(log):
    d = resolved(log)
    n = len(d)
    if n == 0:
        return {"n": 0}
    y, p = d["home_won"].to_numpy(), d["p_home"].to_numpy().clip(EPS, 1 - EPS)
    correct = int(((p > 0.5) == (y == 1)).sum())
    lo, hi = wilson_interval(correct, n)
    return {
        "n": n,
        "correct": correct,
        "accuracy": correct / n,
        "acc_lo": lo,
        "acc_hi": hi,
        "always_home_accuracy": float(y.mean()),          # what picking the home team every time scores
        "log_loss": float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()),
        "brier": float(((p - y) ** 2).mean()),
    }


def calibration_table(log, bins=CAL_BINS):
    """Mean predicted vs actual home-win rate per probability bin, with a 95% interval."""
    d = resolved(log)
    if d.empty:
        return pd.DataFrame(columns=["bin", "n", "predicted", "actual", "lo", "hi"])
    d["bin"] = pd.cut(d["p_home"], bins=bins, include_lowest=True)
    rows = []
    for b, g in d.groupby("bin", observed=True):
        k, n = int(g["home_won"].sum()), len(g)
        lo, hi = wilson_interval(k, n)
        rows.append({"bin": str(b), "n": n, "predicted": g["p_home"].mean(),
                     "actual": k / n, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def accuracy_over_time(log):
    """Running accuracy after each game day."""
    d = resolved(log)
    if d.empty:
        return pd.DataFrame(columns=["game_date", "accuracy", "games"])
    d["correct"] = ((d["p_home"] > 0.5) == (d["home_won"] == 1)).astype(int)
    daily = d.groupby("game_date").agg(correct=("correct", "sum"), games=("correct", "size")).sort_index()
    daily["games"] = daily["games"].cumsum()
    daily["accuracy"] = daily["correct"].cumsum() / daily["games"]
    out = daily.reset_index()[["game_date", "accuracy", "games"]]
    out["game_date"] = pd.to_datetime(out["game_date"])
    return out
