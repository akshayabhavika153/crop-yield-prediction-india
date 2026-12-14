"""Model pipelines, the crop-median baseline, and per-prediction explanations.

Every model is a single scikit-learn Pipeline that takes a raw DataFrame and
does its own encoding. Columns are matched by *name*, so the original app's
bug, where the inference-time column order differed from the training order,
cannot happen.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import DMatrix, XGBRegressor

from .config import DEFAULT_XGB_PARAMS


def _preprocessor(categorical: list[str], numeric: list[str], scale: bool) -> ColumnTransformer:
    num = StandardScaler() if scale else "passthrough"
    return ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("num", num, numeric),
        ],
        verbose_feature_names_out=False,
    )


def _log_target(reg):
    # Yields are heavily skewed (a few crops sit orders of magnitude above the
    # rest), so models learn log(1 + yield) and predictions are mapped back.
    return TransformedTargetRegressor(regressor=reg, func=np.log1p, inverse_func=np.expm1, check_inverse=False)


def build(kind: str, features: dict, seed: int = 0, params: dict | None = None) -> Pipeline:
    cat, num = features["categorical"], features["numeric"]
    if kind == "linear":
        return Pipeline([("prep", _preprocessor(cat, num, scale=True)), ("model", _log_target(Ridge(alpha=1.0)))])
    if kind == "xgboost":
        p = {**DEFAULT_XGB_PARAMS, **(params or {})}
        reg = XGBRegressor(objective="reg:squarederror", random_state=seed, n_jobs=-1, **p)
        return Pipeline([("prep", _preprocessor(cat, num, scale=False)), ("model", _log_target(reg))])
    raise ValueError(f"unknown model '{kind}'")


class CropMedianBaseline:
    """Predicts the training median yield of each crop. Anything useful must beat this."""

    def fit(self, X: pd.DataFrame, y):
        s = pd.Series(np.asarray(y), index=X.index)
        self.by_crop_ = s.groupby(X["Crop"]).median()
        self.global_ = float(s.median())
        return self

    def predict(self, X: pd.DataFrame):
        return X["Crop"].map(self.by_crop_).fillna(self.global_).to_numpy()


def explain(pipeline: Pipeline, X: pd.DataFrame, features: dict) -> pd.DataFrame:
    """Contribution of each input to each prediction, on the log-yield scale.

    Uses XGBoost's exact tree contributions (TreeSHAP). One-hot columns are
    summed back to their original input (e.g. every Crop_* column -> Crop).
    Columns: one per input, plus "baseline" (the model's average log-yield).
    A positive value pushes the forecast up; +0.1 is roughly +10%.
    """
    prep = pipeline.named_steps["prep"]
    booster = pipeline.named_steps["model"].regressor_.get_booster()
    Xt = prep.transform(X)
    contribs = booster.predict(DMatrix(Xt), pred_contribs=True)
    names = list(prep.get_feature_names_out())
    out = pd.DataFrame(0.0, index=X.index, columns=features["categorical"] + features["numeric"] + ["baseline"])
    for j, name in enumerate(names):
        if name in features["numeric"]:
            owner = name  # match numeric inputs exactly first: "Crop_Year" must not be read as a Crop_* column
        else:
            owner = next(c for c in features["categorical"] if name.startswith(c + "_"))
        out[owner] += contribs[:, j]
    out["baseline"] = contribs[:, -1]
    return out
