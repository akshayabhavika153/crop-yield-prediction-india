"""Evaluate everything, write the reports, save the deployable model.

    python -m crop_yield.train --data data/yield_prediction.csv

Steps
  1. data checks                -> reports/data_checks.md
  2. model comparison           -> reports/results.md (+ results.json)
     paper vs forecast features, random vs temporal split, baseline / Ridge / XGBoost
  3. rolling backtest 2008–2019 -> reports/backtest.md
  4. test-set study (2015–2020) -> reports/per_crop.md, reports/importance.md
     per-crop errors, 80% interval coverage, what drives the forecasts
  5. final model on all years   -> models/forecast_xgb.joblib (used by the app)

XGBoost settings come from reports/best_params.json (run crop_yield.tune
first); without it, the defaults in config.py are used.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

from . import __version__
from .config import DEFAULT_XGB_PARAMS, FEATURE_SETS, TARGET, TEST_FROM, VALIDATION_FROM, YEAR
from .data import load
from .evaluate import backtest, calibrate_interval, comparison, data_checks, test_study
from .model import build

COVERAGE = 0.8


def load_params(reports: Path) -> tuple[dict, str]:
    f = reports / "best_params.json"
    if f.exists():
        return json.loads(f.read_text())["params"], f"tuned ({f.as_posix()})"
    return dict(DEFAULT_XGB_PARAMS), "defaults (run `python -m crop_yield.tune` to tune)"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    align = ["---"] + ["---:" if h[0].isdigit() or h in ("R²", "R² (log)", "MAE", "RMSE", "Median % error", "n", "Test rows") or "%" in h else "---" for h in header[1:]]
    return ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|", *["| " + " | ".join(r) + " |" for r in rows]]


def _write(path: Path, text: str):
    path.write_text(text, encoding="utf-8")


def write_reports(out: Path, df, rows, bt, study, q, checks, params_src):
    out.mkdir(parents=True, exist_ok=True)

    c = checks
    _write(out / "data_checks.md", "\n".join([
        "# Data checks",
        "",
        f"- {c['rows']:,} rows, {c['years'][0]}–{c['years'][1]}; the last year has only {c['rows_per_year_max_year']} rows.",
        f"- log(Yield) vs log(Production / Area): correlation **{c['log_yield_vs_production_over_area_corr']:.3f}**. "
        "Yield is essentially Production / Area, so Production leaks the target.",
        f"- Fertilizer / Area: largest spread within any single year = **{c['fertilizer_per_ha_max_within_year_std']:.4f}**. "
        "Every row uses the same national rate for its year, so Fertilizer = Area × rate(year).",
        f"- Pesticide / Area: largest spread within any single year = **{c['pesticide_per_ha_max_within_year_std']:.4f}**. Same construction.",
        "- So Fertilizer and Pesticide add nothing beyond Area and Crop_Year, and are excluded from the forecast model.",
        f"- Annual_Rainfall: at most {c['rainfall_values_per_state_year']} value per state per year (state-level, not crop-specific).",
        f"- {c['crops_with_median_yield_below_5']} of {c['n_crops']} crops have a median yield below 5; "
        f"{c['max_crop_median'][0]} has a median of {c['max_crop_median'][1]:,.0f}. Raw-unit R² is dominated by that gap.",
        "",
    ]))

    lines = [
        "# Results",
        "",
        f"Dataset: {len(df):,} rows, {df[YEAR].min()}–{df[YEAR].max()}, "
        f"{df['Crop'].nunique()} crops, {df['State'].nunique()} states. XGBoost settings: {params_src}.",
        f"Temporal split: train on years < {TEST_FROM}, test on {TEST_FROM} onwards. Random split: 80/20, seed 0.",
        "",
    ]
    lines += _table(
        ["Split", "Features", "Model", "R²", "R² (log)", "MAE", "RMSE", "Median % error"],
        [[r["split"], r["features"], r["model"], f"{r['r2']:.3f}", f"{r['r2_log']:.3f}",
          f"{r['mae']:.2f}", f"{r['rmse']:.2f}", f"{r['mdape']:.1f}%"] for r in rows],
    )
    lines += [
        "",
        "*paper*: the published inputs, including Production (leaks the target).",
        "*forecast*: Crop, Season, State, Crop_Year, Area, Annual_Rainfall — known before harvest.",
        f"80% prediction interval coverage on the temporal test: **{study['coverage']*100:.1f}%** "
        f"(half-width {q:.3f} on log scale, calibrated on {VALIDATION_FROM}–{TEST_FROM - 1}).",
        "",
    ]
    _write(out / "results.md", "\n".join(lines))
    _write(out / "results.json", json.dumps(rows, indent=2))

    bl = ["# Rolling backtest", "",
          "For each year, the model is trained on every earlier year and forecasts that year.", ""]
    if bt.empty:
        bl += ["No year had enough rows (100+) to backtest.", ""]
    else:
        bl += _table(["Year", "Test rows", "XGBoost median % error", "Crop median % error"],
                     [[str(r.year), str(r.n_test), f"{r.xgb_mdape:.1f}%", f"{r.base_mdape:.1f}%"] for r in bt.itertuples()])
        bl += ["", f"Mean over {len(bt)} years: XGBoost **{bt.xgb_mdape.mean():.1f}%**, baseline {bt.base_mdape.mean():.1f}%. "
               f"XGBoost was better in {int((bt.xgb_mdape < bt.base_mdape).sum())} of {len(bt)} years.", ""]
    _write(out / "backtest.md", "\n".join(bl))

    pc = study["per_crop"]
    pc = pc[pc.n >= 30]
    pl = ["# Per-crop errors (test years 2015–2020)", "",
          "Crops with at least 30 test rows, most common first.", ""]
    pl += _table(["Crop", "n", "XGBoost median % error", "Crop median % error"],
                 [[r.crop, str(r.n), f"{r.xgb_mdape:.1f}%", f"{r.base_mdape:.1f}%"] for r in pc.itertuples()])
    pl += ["", f"XGBoost beats the baseline on {int((pc.xgb_mdape < pc.base_mdape).sum())} of {len(pc)} crops.", ""]
    _write(out / "per_crop.md", "\n".join(pl))

    imp = study["importance"]
    il = ["# What drives the forecasts", "",
          "Mean absolute contribution of each input to the predicted log-yield on the test years "
          "(XGBoost tree contributions; one-hot columns summed back to their input). "
          "0.10 is roughly a 10% change in the forecast.", ""]
    il += _table(["Input", "Mean |contribution|"], [[k, f"{v:.3f}"] for k, v in imp.items()])
    il += [""]
    _write(out / "importance.md", "\n".join(il))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/yield_prediction.csv")
    ap.add_argument("--reports", default="reports")
    ap.add_argument("--models", default="models")
    ap.add_argument("--backtest-from", type=int, default=2008)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    reports, models = Path(args.reports), Path(args.models)
    df = load(args.data)
    params, params_src = load_params(reports)
    print(f"XGBoost settings: {params_src}")

    print("1/5 data checks")
    checks = data_checks(df)
    print("2/5 model comparison")
    rows = comparison(df, TEST_FROM, params, args.seed)
    print("3/5 rolling backtest")
    bt = backtest(df, args.backtest_from, int(df[YEAR].max()), params, args.seed)
    print("4/5 test-set study")
    q = calibrate_interval(df, TEST_FROM, params, COVERAGE, args.seed)
    study = test_study(df, TEST_FROM, params, q, args.seed)
    write_reports(reports, df, rows, bt, study, q, checks, params_src)
    print((reports / "results.md").read_text(encoding="utf-8"))

    print("5/5 final model")
    fs = FEATURE_SETS["forecast"]
    final = build("xgboost", fs, seed=args.seed, params=params).fit(df[fs["categorical"] + fs["numeric"]], df[TARGET])
    rain = df.groupby("State")["Annual_Rainfall"]
    bundle = {
        "pipeline": final,
        "features": fs,
        "categories": {c: sorted(df[c].unique().tolist()) for c in fs["categorical"]},
        "year_range": [int(df[YEAR].min()), int(df[YEAR].max())],
        "rainfall_by_state": {"median": rain.median().round(1).to_dict(),
                              "min": rain.min().to_dict(), "max": rain.max().to_dict()},
        "area_by_crop": {"p01": df.groupby("Crop")["Area"].quantile(0.01).to_dict(),
                         "max": df.groupby("Crop")["Area"].max().to_dict()},
        "seen_combinations": sorted({(r.Crop, r.Season, r.State) for r in df[["Crop", "Season", "State"]].itertuples()}),
        "interval": {"coverage": COVERAGE, "log_half_width": q},
        "params": params,
        "version": __version__,
    }
    models.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, models / "forecast_xgb.joblib", compress=3)
    print(f"Saved {models / 'forecast_xgb.joblib'}")


if __name__ == "__main__":
    main()
