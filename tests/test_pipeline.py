"""Tests run on a small synthetic dataset with the real schema, so CI needs no download."""

import io

import numpy as np
import pandas as pd
import pytest

from crop_yield import train as train_mod
from crop_yield.config import FEATURE_SETS, TARGET
from crop_yield.data import clean, load, split
from crop_yield.evaluate import interval, metrics
from crop_yield.model import build, explain
from crop_yield.predict import InputError, forecast, load_model, validate


def make_df(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    crops = {"Rice": 2.5, "Wheat": 3.0, "Maize": 2.0, "Sugarcane": 60.0}
    states = ["Assam", "Punjab", "Kerala", "Bihar"]
    seasons = ["Kharif     ", "Rabi       ", "Whole Year "]  # trailing spaces, as in the raw data
    crop = rng.choice(list(crops), n)
    year = rng.integers(1997, 2021, n)
    rain = rng.uniform(500, 3000, n)
    area = rng.uniform(100, 100_000, n)
    yld = np.array([crops[c] for c in crop]) * (0.7 + rain / 5000) * rng.lognormal(0, 0.15, n)
    rate = 90 + (year - 1997) * 3  # fertilizer is area × a yearly rate, as in the real data
    return clean(pd.DataFrame({
        "Crop": crop, "Crop_Year": year, "Season": rng.choice(seasons, n), "State": rng.choice(states, n),
        "Area": area, "Production": yld * area, "Annual_Rainfall": rain,
        "Fertilizer": area * rate, "Pesticide": area * 0.3, TARGET: yld,
    }))


@pytest.fixture(scope="module")
def df():
    return make_df()


@pytest.fixture(scope="module")
def bundle(df, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("run")
    csv = tmp / "yield_prediction.csv"
    df.to_csv(csv, index=False)
    train_mod.main(["--data", str(csv), "--reports", str(tmp / "reports"), "--models", str(tmp / "models")])
    for name in ["results.md", "backtest.md", "per_crop.md", "importance.md", "data_checks.md"]:
        assert (tmp / "reports" / name).exists(), name
    return load_model(tmp / "models" / "forecast_xgb.joblib")


def test_clean_strips_category_whitespace(df):
    assert set(df["Season"]) == {"Kharif", "Rabi", "Whole Year"}


def test_clean_rejects_missing_columns():
    with pytest.raises(ValueError, match="missing columns"):
        load(io.StringIO("Crop,Yield\nRice,2\n"))


def test_temporal_split_has_no_shared_years(df):
    tr, te = split(df, "temporal", test_from_year=2015)
    assert tr["Crop_Year"].max() < 2015 <= te["Crop_Year"].min()


def test_forecast_features_exclude_leaky_and_derived_columns():
    num = FEATURE_SETS["forecast"]["numeric"]
    assert "Production" not in num and "Fertilizer" not in num and "Pesticide" not in num


def test_prediction_ignores_column_order(df):
    """Regression test for the original app's bug: columns in a different order gave wrong inputs."""
    fs = FEATURE_SETS["forecast"]
    cols = fs["categorical"] + fs["numeric"]
    model = build("xgboost", fs).fit(df[cols], df[TARGET])
    sample = df[cols].head(20)
    np.testing.assert_allclose(model.predict(sample), model.predict(sample[list(reversed(cols))]))


def test_paper_features_leak_the_target(df):
    tr, te = split(df, "random")
    scores = {}
    for name, fs in FEATURE_SETS.items():
        cols = fs["categorical"] + fs["numeric"]
        m = build("xgboost", fs).fit(tr[cols], tr[TARGET])
        scores[name] = metrics(te[TARGET], m.predict(te[cols]))["r2_log"]
    assert scores["paper"] > scores["forecast"]


def test_explanations_add_up_to_the_prediction(df):
    fs = FEATURE_SETS["forecast"]
    cols = fs["categorical"] + fs["numeric"]
    model = build("xgboost", fs).fit(df[cols], df[TARGET])
    X = df[cols].head(10)
    total = explain(model, X, fs).sum(axis=1).to_numpy()
    np.testing.assert_allclose(np.expm1(total), model.predict(X), rtol=1e-3)


def test_explanations_keep_crop_year_separate_from_crop(df):
    """Crop_Year starts with "Crop_", like the one-hot Crop columns; it must not be merged into Crop."""
    fs = FEATURE_SETS["forecast"]
    cols = fs["categorical"] + fs["numeric"]
    d = df.copy()
    d[TARGET] = d[TARGET] * (1 + (d["Crop_Year"] - 1997) * 0.05)  # make the year matter
    model = build("xgboost", fs).fit(d[cols], d[TARGET])
    assert explain(model, d[cols].head(200), fs)["Crop_Year"].abs().mean() > 0.01


def test_interval_contains_the_point_forecast():
    lo, hi = interval([2.0, 50.0], 0.2)
    assert (lo < [2.0, 50.0]).all() and (hi > [2.0, 50.0]).all()


GOOD = dict(Crop="Rice", Season="Kharif ", State="Assam", Crop_Year=2019, Area=5000, Annual_Rainfall=2000)


def test_forecast_end_to_end(bundle):
    r = forecast(bundle, **GOOD)
    assert 0 < r.low < r.value < r.high
    assert 0 < r.value < 20
    assert set(r.drivers) == set(FEATURE_SETS["forecast"]["categorical"] + FEATURE_SETS["forecast"]["numeric"])


@pytest.mark.parametrize("change, message", [
    ({"Crop": "Mango"}, "Unknown Crop"),
    ({"Area": 0}, "Area must be greater"),
    ({"Annual_Rainfall": -5}, "can't be negative"),
    ({"Area": "lots"}, "must be a number"),
    ({"Crop_Year": 1900}, "Crop year must be"),
])
def test_bad_inputs_are_rejected_clearly(bundle, change, message):
    with pytest.raises(InputError, match=message):
        validate(bundle, {**GOOD, **change})


def test_missing_input_is_rejected(bundle):
    values = dict(GOOD)
    values.pop("Area")
    with pytest.raises(InputError, match="Missing inputs: Area"):
        validate(bundle, values)


def test_unusual_inputs_warn(bundle):
    _, warnings = validate(bundle, {**GOOD, "Crop_Year": 2023, "Annual_Rainfall": 20_000})
    assert any("extrapolation" in w for w in warnings)
    assert any("outside" in w and "recorded range" in w for w in warnings)
    _, warnings = validate(bundle, {**GOOD, "Area": 1e9})
    assert any("usual state-level range" in w for w in warnings)
