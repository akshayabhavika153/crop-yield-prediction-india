"""Load the saved model and forecast from plain values.

    from crop_yield.predict import load_model, forecast
    bundle = load_model()
    result = forecast(bundle, Crop="Rice", Season="Kharif", State="Assam",
                      Crop_Year=2019, Area=50000, Annual_Rainfall=2050)
    result.value, result.low, result.high, result.warnings, result.drivers
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .evaluate import interval
from .model import explain

DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "forecast_xgb.joblib"


class InputError(ValueError):
    """Raised when an input can't be used for a forecast."""


@dataclass
class Forecast:
    value: float
    low: float
    high: float
    coverage: float
    drivers: dict[str, float] = field(default_factory=dict)   # input -> % effect on the forecast
    warnings: list[str] = field(default_factory=list)


def load_model(path: str | Path = DEFAULT_MODEL) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No model at {path}. Train one with: python -m crop_yield.train")
    return joblib.load(path)


def validate(bundle: dict, values: dict) -> tuple[dict, list[str]]:
    """Check and normalise inputs. Raises InputError; returns (clean values, warnings)."""
    fs = bundle["features"]
    cols = fs["categorical"] + fs["numeric"]
    missing = [c for c in cols if c not in values or values[c] is None or values[c] == ""]
    if missing:
        raise InputError(f"Missing inputs: {', '.join(missing)}")

    clean, warnings = {}, []
    for c in fs["categorical"]:
        v = str(values[c]).strip()
        known = bundle["categories"][c]
        if v not in known:
            raise InputError(f"Unknown {c} '{v}'. Choose one of: {', '.join(known)}")
        clean[c] = v
    for c in fs["numeric"]:
        try:
            clean[c] = float(values[c])
        except (TypeError, ValueError):
            raise InputError(f"{c} must be a number, got '{values[c]}'") from None
        if not np.isfinite(clean[c]):
            raise InputError(f"{c} must be a finite number")

    if clean["Area"] <= 0:
        raise InputError("Area must be greater than 0 hectares")
    if clean["Annual_Rainfall"] < 0:
        raise InputError("Annual rainfall can't be negative")

    lo, hi = bundle["year_range"]
    if not lo <= clean["Crop_Year"] <= hi + 5:
        raise InputError(f"Crop year must be between {lo} and {hi + 5}")
    if clean["Crop_Year"] > hi:
        warnings.append(f"The model was trained on {lo}–{hi}; later years are extrapolation.")

    rain = bundle["rainfall_by_state"]
    s = clean["State"]
    if not rain["min"][s] * 0.7 <= clean["Annual_Rainfall"] <= rain["max"][s] * 1.3:
        warnings.append(f"Rainfall is far outside {s}'s recorded range "
                        f"({rain['min'][s]:,.0f}–{rain['max'][s]:,.0f} mm); treat the forecast with caution.")
    area = bundle["area_by_crop"]
    if not area["p01"][clean["Crop"]] <= clean["Area"] <= area["max"][clean["Crop"]]:
        warnings.append(f"Area is outside the usual state-level range for {clean['Crop']} "
                        f"({area['p01'][clean['Crop']]:,.0f}–{area['max'][clean['Crop']]:,.0f} ha); "
                        "the data records whole-state totals, not single farms.")
    if (clean["Crop"], clean["Season"], clean["State"]) not in set(map(tuple, bundle["seen_combinations"])):
        warnings.append(f"{clean['Crop']} in {clean['Season']} in {s} never appears in the training data; "
                        "the forecast relies on patterns from other states or seasons.")
    return clean, warnings


def forecast(bundle: dict, **values) -> Forecast:
    clean, warnings = validate(bundle, values)
    fs = bundle["features"]
    row = pd.DataFrame([{c: clean[c] for c in fs["categorical"] + fs["numeric"]}])
    value = float(max(0.0, bundle["pipeline"].predict(row)[0]))
    low, high = interval([value], bundle["interval"]["log_half_width"])
    contrib = explain(bundle["pipeline"], row, fs).iloc[0].drop("baseline")
    drivers = {k: float(np.expm1(v) * 100) for k, v in contrib.sort_values(key=abs, ascending=False).items()}
    return Forecast(value=value, low=float(low[0]), high=float(high[0]),
                    coverage=bundle["interval"]["coverage"], drivers=drivers, warnings=warnings)
