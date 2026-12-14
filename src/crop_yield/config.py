"""Column definitions, feature sets and the year boundaries used for evaluation."""

TARGET = "Yield"
YEAR = "Crop_Year"

CATEGORICAL = ["Crop", "Season", "State"]

REQUIRED_COLUMNS = ["Crop", YEAR, "Season", "State", "Area", "Production",
                    "Annual_Rainfall", "Fertilizer", "Pesticide", TARGET]

# Year boundaries. Nothing from TEST_FROM onwards is used for any decision
# (feature choice, tuning, calibration) — it is only scored at the end.
VALIDATION_FROM = 2012   # 2012–2014: tuning and interval calibration
TEST_FROM = 2015         # 2015–2020: final, untouched test

# The feature set used in the published paper and the original web app.
# It includes Production, and Yield is essentially Production / Area (in this
# dataset log(Yield) and log(Production / Area) correlate at 0.995), so the
# target can be largely reconstructed from two inputs. That is target leakage:
# Production is only known after harvest, so it can't be used to forecast one.
PAPER_FEATURES = {
    "categorical": CATEGORICAL,
    "numeric": ["Area", "Production", "Annual_Rainfall", "Fertilizer", "Pesticide"],
}

# Leakage-free feature set: only information available *before* harvest.
#
# Fertilizer and Pesticide are deliberately excluded. In this dataset they are
# not measurements: every row equals Area × a single national per-hectare rate
# for that year (the per-hectare value has zero spread within any year). They
# carry no information beyond Area and Crop_Year, and removing them does not
# change validation accuracy — see reports/data_checks.md.
FORECAST_FEATURES = {
    "categorical": CATEGORICAL,
    "numeric": [YEAR, "Area", "Annual_Rainfall"],
}

FEATURE_SETS = {"paper": PAPER_FEATURES, "forecast": FORECAST_FEATURES}

# Sensible defaults, replaced by reports/best_params.json once tuning has run.
DEFAULT_XGB_PARAMS = {
    "n_estimators": 800,
    "learning_rate": 0.05,
    "max_depth": 6,
    "min_child_weight": 1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
}
