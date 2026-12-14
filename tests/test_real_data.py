"""Checks against the real dataset. Skipped automatically when data/yield_prediction.csv isn't present
(for example in CI, since the CSV isn't committed)."""

import json
from pathlib import Path

import pytest

from crop_yield.config import FEATURE_SETS, TARGET, TEST_FROM, YEAR
from crop_yield.data import load
from crop_yield.evaluate import mdape
from crop_yield.model import CropMedianBaseline, build

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "yield_prediction.csv"
PARAMS = ROOT / "reports" / "best_params.json"

pytestmark = pytest.mark.skipif(not DATA.exists(), reason="real dataset not present")


@pytest.fixture(scope="module")
def df():
    return load(DATA)


def test_dataset_shape(df):
    assert len(df) == 19_689
    assert (df[YEAR].min(), df[YEAR].max()) == (1997, 2020)


def test_fertilizer_and_pesticide_are_area_times_a_yearly_rate(df):
    for col in ["Fertilizer", "Pesticide"]:
        assert (df[col] / df["Area"]).groupby(df[YEAR]).std().max() < 1e-6


def test_forecast_model_beats_baseline_on_future_years(df):
    fs = FEATURE_SETS["forecast"]
    cols = fs["categorical"] + fs["numeric"]
    train, test = df[df[YEAR] < TEST_FROM], df[df[YEAR] >= TEST_FROM]
    params = json.loads(PARAMS.read_text())["params"] if PARAMS.exists() else None
    xgb = build("xgboost", fs, params=params).fit(train[cols], train[TARGET])
    base = CropMedianBaseline().fit(train[cols], train[TARGET])
    err_xgb = mdape(test[TARGET], xgb.predict(test[cols]))
    err_base = mdape(test[TARGET], base.predict(test[cols]))
    assert err_xgb < 20 and err_xgb < err_base - 10
