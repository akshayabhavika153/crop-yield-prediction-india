"""Audit of version 1: rebuild the original model exactly, then feed it inputs the
way the original Django app did, and measure the damage.

    python analysis/v1_audit.py --data data/yield_prediction.csv

Faithful to the last version of `modelcreation.py`:
  * drop Crop_Year; one-hot State, then Season, then Crop (pd.get_dummies);
  * target = sqrt(Yield); random 80/20 split, random_state=0;
  * StandardScaler on the five numeric columns;
  * XGBRegressor(max_depth=4, learning_rate=0.01, n_estimators=2000, ...).

Then evaluates the same test rows four ways:
  1. as trained (scaled, columns in training order)          -> the score v1 could report
  2. numeric columns not scaled (the app never scaled them)
  3. 2 + one-hot blocks in the app's order (Crop, State, Season)
  4. 3 + rainfall replaced by 0 (the app sent today's precipitation,
     which is 0 mm on a dry day, instead of annual rainfall)
Writes reports/v1_audit.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

NUMERIC = ["Area", "Production", "Annual_Rainfall", "Fertilizer", "Pesticide"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/yield_prediction.csv")
    ap.add_argument("--out", default="reports/v1_audit.md")
    args = ap.parse_args(argv)

    raw = pd.read_csv(args.data)
    d = raw.drop(columns=["Crop_Year"])
    state = pd.get_dummies(d["State"]).astype(float)
    season = pd.get_dummies(d["Season"]).astype(float)
    crop = pd.get_dummies(d["Crop"]).astype(float)
    X = pd.concat([d[NUMERIC], state, season, crop], axis=1)  # training order
    y = np.sqrt(d["Yield"].to_numpy())
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)

    scaler = StandardScaler().fit(Xtr[NUMERIC])
    Xtr_s, Xte_s = Xtr.copy(), Xte.copy()
    Xtr_s[NUMERIC] = scaler.transform(Xtr[NUMERIC])
    Xte_s[NUMERIC] = scaler.transform(Xte[NUMERIC])

    model = XGBRegressor(max_depth=4, learning_rate=0.01, subsample=0.8, colsample_bytree=0.8,
                         colsample_bylevel=0.8, colsample_bynode=0.8, reg_alpha=1.0, reg_lambda=1.0,
                         gamma=1.0, objective="reg:squarederror", n_estimators=2000, random_state=0)
    model.fit(Xtr_s.to_numpy(), ytr)  # bare array: the model never sees column names

    truth = yte ** 2

    def score(Xmat: pd.DataFrame) -> dict:
        pred = np.clip(model.predict(Xmat.to_numpy()), 0, None) ** 2
        return {"r2": r2_score(truth, pred), "mae": mean_absolute_error(truth, pred)}

    app_order = NUMERIC + list(crop.columns) + list(state.columns) + list(season.columns)
    unscaled = Xte.copy()
    reordered = unscaled[app_order].copy()
    reordered.columns = X.columns  # the model reads positions, not names
    dry = unscaled.copy()
    dry["Annual_Rainfall"] = 0.0
    dry = dry[app_order]
    dry.columns = X.columns

    rows = [
        ("1. As trained (what v1 could report)", score(Xte_s)),
        ("2. Numeric inputs not scaled", score(unscaled)),
        ("3. + one-hot blocks in the app's order", score(reordered)),
        ("4. + today's rainfall (0 mm) instead of annual", score(dry)),
    ]
    lines = [
        "# Version 1 audit",
        "",
        f"Rebuilt the original model on {len(raw):,} rows and scored the same {len(Xte):,} test rows "
        "under the conditions of the original web app.",
        "",
        "| Inputs | R² | MAE |",
        "|---|---:|---:|",
        *[f"| {name} | {s['r2']:.3f} | {s['mae']:.2f} |" for name, s in rows],
        "",
        "Rows 2–4 are what the deployed app actually did, cumulatively.",
    ]
    md = "\n".join(lines) + "\n"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
