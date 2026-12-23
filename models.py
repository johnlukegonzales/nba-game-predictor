"""Model factories, recency weighting and walk-forward backtesting (from the v4 notebook)."""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LR_W = "logisticregression__sample_weight"
HGB_W = "sample_weight"


def make_logreg(C=0.01):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=C, max_iter=3000))


def make_hgb():
    return HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.03, max_iter=300, min_samples_leaf=50,
        l2_regularization=1.0, early_stopping=False, random_state=0)


def make_baseline():
    return DummyClassifier(strategy="prior")


def decay_weights(train_seasons, test_season, half_life):
    """A game `half_life` seasons before test_season counts half as much."""
    return 0.5 ** ((test_season - np.asarray(train_seasons)) / half_life)


def backtest(ds, seasons_all, model_factory, cols=None, start=0, end=None,
             half_life=None, weight_param=None):
    """Walk-forward: for each season s in seasons_all[start:end], train on seasons < s."""
    games, X, y = ds.games, ds.X, ds.y
    cols = list(X.columns) if cols is None else cols
    out = []
    for s in seasons_all[start:end]:
        tr = (games["season"] < s).to_numpy() & y.notna().to_numpy()
        te = (games["season"] == s).to_numpy() & y.notna().to_numpy()
        m = model_factory()
        fit_kw = {}
        if half_life is not None:
            fit_kw[weight_param] = decay_weights(games.loc[tr, "season"].to_numpy(), s, half_life)
        m.fit(X.loc[tr, cols], y[tr].astype(int), **fit_kw)
        p = m.predict_proba(X.loc[te, cols])[:, 1]
        out.append(pd.DataFrame({"season": s, "y": y[te].astype(int).to_numpy(), "p": p},
                                index=games.index[te]))
    return pd.concat(out)


def summarize(preds):
    acc = accuracy_score(preds["y"], preds["p"] > 0.5)
    return pd.Series({
        "accuracy": acc,
        "acc_se": np.sqrt(acc * (1 - acc) / len(preds)),
        "log_loss": log_loss(preds["y"], preds["p"]),
        "brier": brier_score_loss(preds["y"], preds["p"]),
        "n_games": len(preds),
    })
