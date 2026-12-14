"""Tune XGBoost on past years only, then save the best settings.

    python -m crop_yield.tune --data data/yield_prediction.csv

Trains on years before 2012 and scores on 2012–2014. The 2015–2020 test years
are never touched here. The score is the mean absolute error of log(1 + yield),
which treats a 20% miss on rice the same as a 20% miss on sugarcane.
Writes reports/best_params.json, which train.py picks up automatically.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .config import DEFAULT_XGB_PARAMS, FEATURE_SETS, TARGET, TEST_FROM, VALIDATION_FROM, YEAR
from .data import load
from .model import build

SPACE = {
    "n_estimators": [300, 600, 1000, 1500],
    "learning_rate": [0.02, 0.03, 0.05, 0.08, 0.1],
    "max_depth": [4, 5, 6, 8, 10],
    "min_child_weight": [1, 3, 5, 10],
    "subsample": [0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "reg_lambda": [0.5, 1.0, 3.0, 10.0],
}


def log_mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.log1p(np.asarray(y_true)) - np.log1p(np.clip(y_pred, 0, None)))))


def tune(df, n_trials: int = 25, seed: int = 0):
    fs = FEATURE_SETS["forecast"]
    cols = fs["categorical"] + fs["numeric"]
    train = df[df[YEAR] < VALIDATION_FROM]
    val = df[(df[YEAR] >= VALIDATION_FROM) & (df[YEAR] < TEST_FROM)]
    rng = np.random.default_rng(seed)
    trials = [dict(DEFAULT_XGB_PARAMS)]  # always include the defaults as trial 0
    for _ in range(n_trials - 1):
        trials.append({k: v[rng.integers(len(v))] for k, v in SPACE.items()})
    results = []
    for i, params in enumerate(trials):
        params = {k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()}
        m = build("xgboost", fs, seed=seed, params=params).fit(train[cols], train[TARGET])
        score = log_mae(val[TARGET], m.predict(val[cols]))
        results.append({"trial": i, "log_mae": score, "params": params})
        print(f"trial {i:2d}  log-MAE {score:.4f}  {params}")
    results.sort(key=lambda r: r["log_mae"])
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/yield_prediction.csv")
    ap.add_argument("--trials", type=int, default=25)
    ap.add_argument("--reports", default="reports")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    results = tune(load(args.data), args.trials, args.seed)
    best = results[0]
    default = next(r for r in results if r["trial"] == 0)
    out = {
        "selected_on": f"train < {VALIDATION_FROM}, validate {VALIDATION_FROM}–{TEST_FROM - 1}",
        "metric": "log-MAE (lower is better)",
        "best_log_mae": best["log_mae"],
        "default_log_mae": default["log_mae"],
        "params": best["params"],
        "trials": results,
    }
    Path(args.reports).mkdir(parents=True, exist_ok=True)
    (Path(args.reports) / "best_params.json").write_text(json.dumps(out, indent=2))
    print(f"\nBest log-MAE {best['log_mae']:.4f} (defaults {default['log_mae']:.4f})")
    print(f"Saved {Path(args.reports) / 'best_params.json'}")


if __name__ == "__main__":
    main()
