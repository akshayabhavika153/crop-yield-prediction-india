# Crop Yield Prediction for Indian States

[![tests](https://github.com/akshayabhavika153/crop-yield-prediction-india/actions/workflows/ci.yml/badge.svg)](https://github.com/akshayabhavika153/crop-yield-prediction-india/actions/workflows/ci.yml)

This project forecasts state-level crop yields in India using only information known before harvest. It uses XGBoost on 19,689 records covering 1997–2020, 55 crops and 30 states. Every forecast comes with an 80% range and an explanation of what drove it.

It's version 2 of our paper ***Predicting Annual Crop Yields in India's States: Leveraging XGBoost Techniques for a Web-Based Machine Learning Model*** (IJRTI, March 2025). When I revisited the original code, I found that the published score hid real problems. This repository measures them, fixes them, and reports what the model can actually do.

## Results at a glance

Each model was trained on 1997–2014 and tested on 2015–2020. None of those test years were used for any decision: not features, not tuning, not calibration.

| Model | Median % error | MAE |
|---|---:|---:|
| Crop median (baseline: the crop's usual yield) | 35.5% | 25.39 |
| Ridge regression | 33.7% | 31.59 |
| **Tuned XGBoost (this repo)** | **14.7%** | **9.23** |

- **Rolling backtest, 2008–2019.** Forecasting each year from all earlier years gives an average of **12.0%** median error, against 34.2% for the baseline. XGBoost is better in **12 of 12 years**.
- **Per crop.** It beats the baseline on **48 of 49 crops**. Examples: rice 7.1%, coconut 6.2%, wheat 13.7%, onion 24.4%. The exception is "other oilseeds" (see [`reports/per_crop.md`](reports/per_crop.md)).
- **Uncertainty.** The 80% prediction range contained the true yield **79.1%** of the time on the test years.

Full reports are in [`reports/`](reports).

<p align="center"><img src="docs/demo.png" alt="Streamlit demo showing a rice yield forecast for Punjab with an 80% range and the inputs that drove it" width="600"></p>

---

## What I found in version 1

### 1. The headline R² mostly measured which crop it was
The paper reported **R² = 0.97**. On the same metric, a model that only knows the crop's name, and predicts that crop's median, scores **R² = 0.85**. 47 of 55 crops have a median yield below 5, while coconut's median is 8,466, so R² in raw units mostly rewards getting the crop right. That's why this repo reports median percentage error.

### 2. Target leakage
`Production` was an input, and Yield is essentially Production ÷ Area: log(Yield) and log(Production ÷ Area) correlate at **0.995**. Production is only known after harvest, so a model that needs it can't forecast. The original web form asked the user to type in Production, which means they would already have known the yield.

### 3. Fertilizer and pesticide aren't measurements
In this dataset, every row's Fertilizer equals **Area × one national per-hectare rate for that year**. The per-hectare value has zero spread within every year, and Pesticide is built the same way. They carry no information beyond Area and Year. Removing them doesn't change validation accuracy, so version 2 doesn't use them. The paper's discussion of fertilizer and pesticide effects can't be supported by this data. See [`reports/data_checks.md`](reports/data_checks.md).

### 4. The deployed app fed the model scrambled inputs
I rebuilt the original model exactly and scored the same 3,938 test rows the way the Django app supplied them ([`analysis/v1_audit.py`](analysis/v1_audit.py)):

| Inputs to the v1 model | R² | MAE |
|---|---:|---:|
| As trained (what v1 could report) | 0.963 | 9.43 |
| Numeric inputs not scaled (training scaled them; the app didn't) | 0.621 | 141.22 |
| + one-hot columns in the app's order (crop → state → season, but training used state → season → crop) | −0.182 | 201.41 |
| + today's rainfall from a weather API (0 mm on a dry day) instead of annual rainfall | −0.331 | 207.51 |

The model was trained on a bare NumPy array, so it couldn't notice the mismatch. Under the app's conditions it was **worse than always predicting the average**, and nothing raised an error.

### 5. Other issues
- **Random split only.** Neighbouring years of the same crop and state appeared in both the training and test data.
- **The shipped `model.joblib` didn't match the training script.** It had 4,000 trees on raw yield, while the script trains 2,000 trees on √yield, and the app squared the output.
- **Hard-coded secrets and paths.** The code contained an API key, a Django `SECRET_KEY` and Windows file paths.

## How version 2 works

**Inputs:** Crop, Season, State, Crop_Year, Area and Annual_Rainfall. All of these are known before harvest.

| Step | What happens | Where |
|---|---|---|
| Load and check | Validates the 10 columns, strips hidden spaces (`"Kharif     "` → `"Kharif"`) and drops rows with zero area | `data.py` |
| Encode | One-hot encodes Crop, Season and State *inside* a scikit-learn Pipeline, matching columns by name | `model.py` |
| Learn | XGBoost learns log(1 + yield), so coconut's huge numbers don't dominate | `model.py` |
| Tune | 25 random settings, trained on years before 2012 and scored on 2012–2014. This cut validation error by 10% (log-MAE 0.179 → 0.161) | `tune.py` |
| Evaluate | Compares features × splits × models, runs a rolling backtest, breaks results down per crop, and measures interval coverage | `evaluate.py`, `train.py` |
| Uncertainty | Split-conformal 80% interval: the size of errors on 2012–2014 sets the range width | `evaluate.py` |
| Explain | XGBoost's exact tree contributions (TreeSHAP), with one-hot columns summed back to their input | `model.py` |
| Serve | Validates inputs (unknown crop, negative rainfall, …) with clear errors, and warns on unusual inputs | `predict.py` |

**What drives the forecasts** (mean effect on the test years, from [`reports/importance.md`](reports/importance.md)):

| Input | Crop | State | Year | Area | Season | Rainfall |
|---|---:|---:|---:|---:|---:|---:|
| Mean contribution (log scale, 0.1 ≈ 10%) | 0.600 | 0.113 | 0.081 | 0.067 | 0.043 | 0.028 |

Crop dominates, as expected. Rainfall has the smallest effect because it's one annual number per state. It can't capture *when* the rain fell, which matters most for crops.

## Full comparison

| Split | Features | Model | R² | R² (log) | MAE | Median % error |
|---|---|---|---:|---:|---:|---:|
| random | paper | XGBoost | 0.972 | 0.986 | 7.66 | 6.2% |
| random | forecast | XGBoost | 0.970 | 0.955 | 8.26 | 10.4% |
| temporal | paper | XGBoost | 0.970 | 0.980 | 9.78 | 8.8% |
| temporal | crop only | Crop median | 0.852 | 0.798 | 25.39 | 35.5% |
| temporal | forecast | Ridge | 0.784 | 0.840 | 31.59 | 33.7% |
| **temporal** | **forecast** | **XGBoost** | **0.975** | **0.937** | **9.23** | **14.7%** |

- **Including Production** (*paper*) cuts the error to 8.8%, but that information doesn't exist at forecast time.
- **Random splits look better** than testing on future years: 10.4% vs 14.7%.
- **Ridge barely beats the baseline**, which shows the relationships are non-linear.

All rows are in [`reports/results.md`](reports/results.md).

## Limitations

- **State-level data.** One number per state hides district- and farm-level variation. The app warns when the area entered is outside the state-level range.
- **One weather input.** Annual rainfall says nothing about timing, temperature or drought. Monthly weather data is the most promising next step.
- **No soil, irrigation or seed data.**
- **Yield units aren't documented per crop** in the source data.
- **2020 has only 37 rows**, so it's left out of the backtest.

## Run it

Needs Python 3.10–3.13.

**On a Mac**, XGBoost needs the OpenMP runtime first. Install [Homebrew](https://brew.sh), then run `brew install libomp`. Without it, imports fail with `XGBoost Library (libxgboost.dylib) could not be loaded`.

```bash
git clone https://github.com/akshayabhavika153/crop-yield-prediction-india.git
cd crop-yield-prediction-india
python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt

pytest -q                               # tests (no dataset needed)
streamlit run app/streamlit_app.py      # demo (uses the committed model)
```

To reproduce every number, put the dataset at `data/yield_prediction.csv` (see [`data/README.md`](data/README.md)), then run:

```bash
export PYTHONPATH=src                   # Windows PowerShell: $env:PYTHONPATH="src"
python -m crop_yield.tune  --data data/yield_prediction.csv   # ~30 s  -> reports/best_params.json
python -m crop_yield.train --data data/yield_prediction.csv   # ~3 min -> reports/*.md, models/forecast_xgb.joblib
python analysis/v1_audit.py --data data/yield_prediction.csv  # ~5 s   -> reports/v1_audit.md
```

The results are deterministic. Running these commands again reproduces the reports exactly.

**On Windows (PowerShell):**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1      # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements.txt
pytest -q
streamlit run app/streamlit_app.py
$env:PYTHONPATH="src"           # then the tune / train / audit commands above
```

## Use it from Python

```python
from crop_yield.predict import load_model, forecast

r = forecast(load_model(), Crop="Rice", Season="Kharif", State="Punjab",
             Crop_Year=2019, Area=10000, Annual_Rainfall=513)
r.value, r.low, r.high   # forecast and 80% range
r.drivers                # % effect of each input
r.warnings               # e.g. combination never seen in training
```

## Project structure

```
src/crop_yield/
  config.py      feature sets, year boundaries, default settings
  data.py        load, validate, clean, random/temporal split
  model.py       pipelines, crop-median baseline, explanations
  tune.py        hyperparameter search on 2012–2014
  evaluate.py    metrics, backtest, intervals, per-crop study, data checks
  train.py       runs everything, writes reports/, saves the model
  predict.py     input validation and forecasting
analysis/v1_audit.py   rebuilds the v1 model and measures the app's input errors
app/streamlit_app.py   demo
docs/demo.png          screenshot of the demo
models/                trained model (committed so the demo runs without the dataset)
reports/               generated results (committed)
tests/                 20 tests; 3 also check the real dataset when it's present
```

## Paper

> Deepika K, G Samaira, Akula Sreeram, B. Akshaya Bhavika, Reyyi Kusum.
> *Predicting Annual Crop Yields in India's States: Leveraging XGBoost Techniques for a Web-Based Machine Learning Model.*
> International Journal for Research Trends and Innovation (IJRTI), March 2025.
> Department of Computer Science & Engineering, Parul University. Mentors: Dr. Vaibhav Gandhi, Dr. Swati Sharma.
<!-- TODO: add the paper link -->

Version 1 was a Django web app with user registration. It isn't included here because it contained credentials and machine-specific paths.

## Licence

MIT. See [LICENSE](LICENSE).
