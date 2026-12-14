"""Metrics and the evaluation studies used by train.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .config import FEATURE_SETS, TARGET, VALIDATION_FROM, YEAR
from .data import split
from .model import CropMedianBaseline, build, explain


def mdape(y_true, y_pred) -> float:
    """Median absolute % error on rows with a non-zero yield."""
    y_true, y_pred = np.asarray(y_true, float), np.clip(np.asarray(y_pred, float), 0, None)
    m = y_true > 0
    return float(np.median(np.abs(y_pred[m] - y_true[m]) / y_true[m]) * 100)


def metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.clip(np.asarray(y_pred, float), 0, None)
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "r2_log": float(r2_score(np.log1p(y_true), np.log1p(y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mdape": mdape(y_true, y_pred),
    }


def _fit(kind, fs, train, params, seed):
    cols = fs["categorical"] + fs["numeric"]
    if kind == "baseline":
        return CropMedianBaseline().fit(train[cols], train[TARGET])
    return build(kind, fs, seed=seed, params=params if kind == "xgboost" else None).fit(train[cols], train[TARGET])


def comparison(df, test_from, params, seed=0) -> list[dict]:
    """Every split × feature set × model."""
    rows = []
    names = {"baseline": "Crop median", "linear": "Ridge", "xgboost": "XGBoost"}
    for split_name in ["random", "temporal"]:
        train, test = split(df, split_name, test_from_year=test_from, seed=seed)
        for fs_name, fs in FEATURE_SETS.items():
            cols = fs["categorical"] + fs["numeric"]
            for kind in ["baseline", "linear", "xgboost"]:
                if kind == "baseline" and fs_name != "forecast":
                    continue  # the baseline only uses Crop; report it once per split
                m = _fit(kind, fs, train, params, seed)
                rows.append({
                    "split": split_name,
                    "features": "crop only" if kind == "baseline" else fs_name,
                    "model": names[kind],
                    "n_train": len(train), "n_test": len(test),
                    **metrics(test[TARGET], m.predict(test[cols])),
                })
    return rows


def backtest(df, first_year, last_year, params, seed=0, min_rows=100) -> pd.DataFrame:
    """Expanding window: for each year Y, train on every year before Y, forecast Y."""
    fs = FEATURE_SETS["forecast"]
    cols = fs["categorical"] + fs["numeric"]
    rows = []
    for year in range(first_year, last_year + 1):
        train, test = df[df[YEAR] < year], df[df[YEAR] == year]
        if len(test) < min_rows or train.empty:  # 2020 has too few rows to score reliably
            continue
        xgb = _fit("xgboost", fs, train, params, seed)
        base = _fit("baseline", fs, train, params, seed)
        rows.append({
            "year": year, "n_test": len(test),
            "xgb_mdape": mdape(test[TARGET], xgb.predict(test[cols])),
            "base_mdape": mdape(test[TARGET], base.predict(test[cols])),
        })
    return pd.DataFrame(rows, columns=["year", "n_test", "xgb_mdape", "base_mdape"])


def calibrate_interval(df, test_from, params, coverage=0.8, seed=0) -> float:
    """Split-conformal half-width on the log scale.

    Train on years before VALIDATION_FROM, measure |log error| on the
    validation years, and take its `coverage` quantile. A forecast p then gets
    the interval [p·e^-q, p·e^q] (computed on log(1 + yield)).
    """
    fs = FEATURE_SETS["forecast"]
    cols = fs["categorical"] + fs["numeric"]
    train = df[df[YEAR] < VALIDATION_FROM]
    cal = df[(df[YEAR] >= VALIDATION_FROM) & (df[YEAR] < test_from)]
    m = _fit("xgboost", fs, train, params, seed)
    resid = np.abs(np.log1p(cal[TARGET].to_numpy()) - np.log1p(np.clip(m.predict(cal[cols]), 0, None)))
    n = len(resid)
    return float(np.quantile(resid, min(1.0, np.ceil((n + 1) * coverage) / n)))


def interval(pred, q):
    lp = np.log1p(np.clip(np.asarray(pred, float), 0, None))
    return np.clip(np.expm1(lp - q), 0, None), np.expm1(lp + q)


def test_study(df, test_from, params, q, seed=0) -> dict:
    """Fit on years before test_from; per-crop errors, interval coverage, importance."""
    fs = FEATURE_SETS["forecast"]
    cols = fs["categorical"] + fs["numeric"]
    train, test = df[df[YEAR] < test_from], df[df[YEAR] >= test_from]
    xgb = _fit("xgboost", fs, train, params, seed)
    base = _fit("baseline", fs, train, params, seed)
    p_xgb, p_base = xgb.predict(test[cols]), base.predict(test[cols])

    lo, hi = interval(p_xgb, q)
    y = test[TARGET].to_numpy()
    cover = float(np.mean((y >= lo) & (y <= hi)))

    per_crop = []
    for crop, idx in test.groupby("Crop").groups.items():
        sel = test.index.get_indexer(idx)
        per_crop.append({
            "crop": crop, "n": len(sel),
            "xgb_mdape": mdape(y[sel], p_xgb[sel]),
            "base_mdape": mdape(y[sel], p_base[sel]),
        })
    per_crop = pd.DataFrame(per_crop).sort_values("n", ascending=False)

    contrib = explain(xgb, test[cols], fs).drop(columns="baseline")
    importance = contrib.abs().mean().sort_values(ascending=False)

    return {"coverage": cover, "per_crop": per_crop, "importance": importance}


def data_checks(df) -> dict:
    """Facts about the dataset that shape the modelling choices."""
    ratio_corr = float(np.corrcoef(np.log1p(df[TARGET]), np.log1p(df["Production"] / df["Area"]))[0, 1])
    fert_spread = float((df["Fertilizer"] / df["Area"]).groupby(df[YEAR]).std().max())
    pest_spread = float((df["Pesticide"] / df["Area"]).groupby(df[YEAR]).std().max())
    rain_per_state_year = int(df.groupby(["State", YEAR])["Annual_Rainfall"].nunique().max())
    crop_medians = df.groupby("Crop")[TARGET].median()
    return {
        "rows": len(df),
        "years": [int(df[YEAR].min()), int(df[YEAR].max())],
        "rows_per_year_max_year": int((df[YEAR] == df[YEAR].max()).sum()),
        "log_yield_vs_production_over_area_corr": ratio_corr,
        "fertilizer_per_ha_max_within_year_std": fert_spread,
        "pesticide_per_ha_max_within_year_std": pest_spread,
        "rainfall_values_per_state_year": rain_per_state_year,
        "crops_with_median_yield_below_5": int((crop_medians < 5).sum()),
        "n_crops": int(crop_medians.size),
        "max_crop_median": [str(crop_medians.idxmax()), float(crop_medians.max())],
    }
