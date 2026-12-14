"""Loading, cleaning and splitting the dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .config import CATEGORICAL, REQUIRED_COLUMNS, TARGET, YEAR


def load(path: str | Path) -> pd.DataFrame:
    """Read the CSV, validate its schema and return a cleaned frame."""
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    return clean(df)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Category labels in the raw data carry trailing spaces ("Kharif     "),
    # which silently break one-hot lookups at prediction time.
    for col in CATEGORICAL:
        df[col] = df[col].astype(str).str.strip()
    df = df.dropna(subset=[TARGET])
    # A yield needs a positive cultivated area.
    df = df[df["Area"] > 0]
    df = df[df[TARGET] >= 0]
    return df.reset_index(drop=True)


def split(df: pd.DataFrame, how: str = "temporal", test_from_year: int = 2015,
          test_size: float = 0.2, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (train, test).

    temporal: train on years before `test_from_year`, test on that year onwards.
              This is how the model would really be used: predicting a season
              it has never seen.
    random:   a shuffled split, as in the original paper. Optimistic, because
              the same crop/state/year combinations appear on both sides.
    """
    if how == "temporal":
        train = df[df[YEAR] < test_from_year]
        test = df[df[YEAR] >= test_from_year]
        if train.empty or test.empty:
            raise ValueError(f"temporal split at {test_from_year} leaves an empty side; "
                             f"years in data: {df[YEAR].min()}–{df[YEAR].max()}")
        return train.reset_index(drop=True), test.reset_index(drop=True)
    if how == "random":
        test = df.sample(frac=test_size, random_state=seed)
        train = df.drop(test.index)
        return train.reset_index(drop=True), test.reset_index(drop=True)
    raise ValueError(f"unknown split '{how}'")
