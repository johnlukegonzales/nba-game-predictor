"""Train the NBA predictor end to end and save a versioned artifact.

    python train.py --csv data/nba_games_extended.csv --out data/model.joblib
    python train.py --csv ... --player-games data/player_games.csv.gz --out ...     # adds injury-aware models

Mirrors the v4 notebook: Elo tuned on older seasons, C tuned with TimeSeriesSplit on older seasons,
recency half-life chosen on older seasons, honest scoring on the last HOLDOUT seasons. Then it refits the
chosen model on all completed games and saves it with everything the live pipeline needs.

With --player-games, every model also gets an "_inj" twin that sees how much rotation talent each team
is missing. Held-out, those twins use the players who ACTUALLY sat out (an oracle). Live, the injury report is
only a forecast of who sits, so expect the live gain to be smaller than the gain shown here.
If an injury-aware model wins, the artifact also stores the best plain model as a per-game fallback.
"""
import argparse
import datetime as dt
import os

import joblib
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

import absences as ab
from features import build_dataset, clean_games, run_elo
from models import (HGB_W, LR_W, backtest, decay_weights, make_baseline, make_hgb,
                    make_logreg, summarize)

HOLDOUT = 3
MIN_GAIN = 0.0005          # recency weighting must beat unweighted by this much log loss
HALF_LIVES = [None, 1, 2, 3, 5]


def tune_elo(df, tune_seasons):
    grid = [(k, hca, carry) for k in (10, 15, 20, 30) for hca in (25, 35, 50, 75, 100)
            for carry in (0.4, 0.5, 0.6, 0.75, 0.9)]
    scores = []
    for k, hca, carry in grid:
        _, g = run_elo(df, k, hca, carry)
        g = g[g["season"].isin(tune_seasons)]
        scores.append((log_loss(g["won"], g["p_home"]), k, hca, carry))
    table = pd.DataFrame(scores, columns=["log_loss", "k", "hca", "carry"]).sort_values("log_loss")
    best = table.iloc[0]
    return {"k": float(best["k"]), "hca": float(best["hca"]), "carry": float(best["carry"])}, table


def load_absences(player_games_path, df):
    from update_players import load_player_games
    pg = load_player_games(player_games_path)
    keys = df[["date", "team"]].drop_duplicates().assign(_k=1)
    cover = pg.merge(keys, on=["date", "team"], how="left")["_k"].notna().mean()
    print(f"player rows that line up with a team-game in your data: {cover:.1%}"
          + ("   <-- LOW: check team abbreviations and dates before trusting the injury results" if cover < 0.97 else ""))
    absent = ab.compute_absences(pg, df[["date", "team"]])
    agg = ab.aggregate_absences(absent)
    n_tg = df[["date", "team"]].drop_duplicates().shape[0]
    print(f"player table: {len(pg):,} rows | absences: {len(absent):,} player-games over {len(agg):,} team-games "
          f"({len(agg) / n_tg:.0%} of team-games have someone missing)")
    return agg


def main(csv, out, player_games=None, min_games=10):
    raw = pd.read_csv(csv, index_col=0)
    df, stat_cols = clean_games(raw)

    seasons_all = sorted(df["season"].unique())
    holdout_start = len(seasons_all) - HOLDOUT
    tune_seasons = seasons_all[1:holdout_start]          # first season is Elo burn-in
    print("tune on:", tune_seasons, "| held out:", seasons_all[holdout_start:])

    elo_params, elo_table = tune_elo(df, tune_seasons)
    print("best Elo:", elo_params)
    edge = {"k": (10, 30), "hca": (25, 100), "carry": (0.4, 0.9)}
    at_edge = [n for n, (lo, hi) in edge.items() if elo_params[n] in (lo, hi)]
    if at_edge:
        print("note: best Elo value sits on the edge of the search grid for:", at_edge)

    absences = None
    if player_games and os.path.exists(player_games):
        absences = load_absences(player_games, df)
    elif player_games:
        print(f"note: {player_games} not found, training without injury features")

    ds = build_dataset(df, stat_cols, elo_params, min_games, absences=absences)
    assert sorted(ds.games["season"].unique()) == seasons_all
    print(ds.X.shape, "home win rate:", round(ds.y.mean(), 3))

    # --- tune C per feature set on the tuning seasons only
    tune_mask = ds.games["season"].isin(seasons_all[:holdout_start])
    best_C = {}
    for name, cols in ds.feature_sets.items():
        search = GridSearchCV(
            make_logreg(), {"logisticregression__C": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 0.3, 1]},
            cv=TimeSeriesSplit(n_splits=4), scoring="neg_log_loss")
        search.fit(ds.X.loc[tune_mask, cols], ds.y[tune_mask].astype(int))
        best_C[name] = search.best_params_["logisticregression__C"]
    print("best C:", best_C)

    fs = ds.feature_sets
    MODELS = {
        "logreg_core":    (lambda: make_logreg(best_C["core"]),    fs["core"],    LR_W),
        "logreg_minimal": (lambda: make_logreg(best_C["minimal"]), fs["minimal"], LR_W),
        "hgb_core":       (make_hgb,                               fs["core"],    HGB_W),
    }
    FULL = {"logreg_full": ("full", fs["full"])}
    if absences is not None:
        MODELS.update({
            "logreg_core_inj":    (lambda: make_logreg(best_C["core_inj"]),    fs["core_inj"],    LR_W),
            "logreg_minimal_inj": (lambda: make_logreg(best_C["minimal_inj"]), fs["minimal_inj"], LR_W),
            "hgb_core_inj":       (make_hgb,                                   fs["core_inj"],    HGB_W),
        })
        FULL["logreg_full_inj"] = ("full_inj", fs["full_inj"])

    # --- recency half-life, chosen on tuning seasons only
    tune_start = max(2, holdout_start - 5)
    rows = []
    for name, (factory, cols, wp) in MODELS.items():
        for hl in HALF_LIVES:
            p = backtest(ds, seasons_all, factory, cols, start=tune_start, end=holdout_start,
                         half_life=hl, weight_param=wp)
            rows.append((name, "none" if hl is None else hl, log_loss(p["y"], p["p"])))
    hl_table = pd.DataFrame(rows, columns=["model", "half_life", "log_loss"]).pivot(
        index="model", columns="half_life", values="log_loss")
    print(hl_table.round(4))
    best_hl = {}
    for name in MODELS:
        base, cand = hl_table.loc[name, "none"], hl_table.loc[name].drop("none")
        best_hl[name] = int(cand.idxmin()) if base - cand.min() >= MIN_GAIN else None
    print("half-lives:", best_hl)

    # --- held-out evaluation (last HOLDOUT seasons)
    bt = lambda *a, **k: backtest(ds, seasons_all, *a, start=holdout_start, **k)
    results = {"home_baseline": bt(make_baseline),
               "elo_only": bt(lambda: make_logreg(1.0), cols=["diff_elo"])}
    for name, (setname, cols) in FULL.items():
        results[name] = bt(lambda s=setname: make_logreg(best_C[s]), cols=cols)
    for name, (factory, cols, wp) in MODELS.items():
        results[name] = bt(factory, cols=cols)
        if best_hl[name] is not None:
            results[f"{name}_w{best_hl[name]}"] = bt(factory, cols=cols, half_life=best_hl[name], weight_param=wp)

    def best_key(name):
        return f"{name}_w{best_hl[name]}" if best_hl[name] else name
    ens_variants = {"ensemble_core": ("logreg_core", "hgb_core")}
    if absences is not None:
        ens_variants["ensemble_core_inj"] = ("logreg_core_inj", "hgb_core_inj")
    for ens, (lr_name, hgb_name) in ens_variants.items():
        e = results[best_key(lr_name)].copy()
        e["p"] = (results[best_key(lr_name)]["p"] + results[best_key(hgb_name)]["p"]) / 2
        results[ens] = e
    table = pd.DataFrame({n: summarize(p) for n, p in results.items()}).T.round(4)
    print(table)

    if absences is not None:
        print("\ninjury features, held-out log loss (lower is better; absences here are the true ones, i.e. an oracle):")
        for plain in ("logreg_core", "logreg_minimal", "hgb_core", "ensemble_core"):
            a, b = table.loc[plain, "log_loss"], table.loc[plain + "_inj", "log_loss"]
            print(f"  {plain:<16} {a:.4f} -> {b:.4f}   ({b - a:+.4f}),  accuracy "
                  f"{table.loc[plain, 'accuracy']:.4f} -> {table.loc[plain + '_inj', 'accuracy']:.4f}")

    # --- choose the deployed model: lowest held-out log loss among real candidates.
    # (Selection on the held-out seasons is mildly optimistic; the live prediction log is the clean test.)
    candidates = [n for n in table.index if n not in ("home_baseline", "elo_only")]
    winner = table.loc[candidates, "log_loss"].idxmin()
    plain_candidates = [n for n in candidates if "_inj" not in n]
    fallback_name = table.loc[plain_candidates, "log_loss"].idxmin()
    uses_injuries = "_inj" in winner
    print("deploying:", winner, "| injury-aware" if uses_injuries else "| plain",
          "| fallback:", fallback_name if uses_injuries else "same")

    # --- refit on all completed games, weights relative to the latest season
    played = ds.y.notna().to_numpy()
    latest_season = ds.games["season"].max()

    def parts(key):
        if key == "ensemble_core":
            return [(best_key("logreg_core"), "logreg_core"), (best_key("hgb_core"), "hgb_core")]
        if key == "ensemble_core_inj":
            return [(best_key("logreg_core_inj"), "logreg_core_inj"), (best_key("hgb_core_inj"), "hgb_core_inj")]
        return [(key, key.split("_w")[0])]

    def fit_members(key):
        members = []
        for member_key, base in parts(key):
            if base in FULL:
                setname, cols = FULL[base]
                factory, wp = (lambda s=setname: make_logreg(best_C[s])), LR_W
            else:
                factory, cols, wp = MODELS[base]
            hl = int(member_key.split("_w")[1]) if "_w" in member_key else None   # "_w3" suffix = half-life 3
            m, kw = factory(), {}
            if hl is not None:
                kw[wp] = decay_weights(ds.games.loc[played, "season"].to_numpy(), latest_season, hl)
            m.fit(ds.X.loc[played, cols], ds.y[played].astype(int), **kw)
            members.append({"name": member_key, "model": m, "cols": cols})
        return members

    members = fit_members(winner)
    artifact = {
        "version": f"{dt.date.today().isoformat()}-{winner}",
        "model_name": winner,
        "members": members,
        "uses_injuries": uses_injuries,
        "fallback_members": fit_members(fallback_name) if uses_injuries else members,
        "fallback_name": fallback_name if uses_injuries else winner,
        "absence_params": {"form_games": ab.FORM_GAMES, "min_form_games": ab.MIN_FORM_GAMES,
                           "min_minutes": ab.MIN_MINUTES, "status_weight": ab.STATUS_WEIGHT} if uses_injuries else None,
        "stat_cols": stat_cols,
        "elo_params": elo_params,
        "min_games": min_games,
        "train_cutoff": str(ds.games.loc[played, "date"].max().date()),
        "heldout_table": table,
    }
    joblib.dump(artifact, out)
    print(f"saved {out} | version {artifact['version']} | trained through {artifact['train_cutoff']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="nba_games_extended.csv")
    ap.add_argument("--out", default="model.joblib")
    ap.add_argument("--player-games", default=None, help="data/player_games.csv.gz to add injury-aware models")
    a = ap.parse_args()
    main(a.csv, a.out, a.player_games)
