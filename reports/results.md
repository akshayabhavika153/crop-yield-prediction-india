# Results

Dataset: 19,689 rows, 1997–2020, 55 crops, 30 states. XGBoost settings: tuned (reports/best_params.json).
Temporal split: train on years < 2015, test on 2015 onwards. Random split: 80/20, seed 0.

| Split | Features | Model | R² | R² (log) | MAE | RMSE | Median % error |
|---|---|---|---:|---:|---:|---:|---:|
| random | paper | Ridge | 0.646 | 0.859 | 37.41 | 523.59 | 35.0% |
| random | paper | XGBoost | 0.972 | 0.986 | 7.66 | 147.00 | 6.2% |
| random | crop only | Crop median | 0.843 | 0.839 | 27.40 | 348.53 | 33.9% |
| random | forecast | Ridge | 0.698 | 0.862 | 35.34 | 483.84 | 34.5% |
| random | forecast | XGBoost | 0.970 | 0.955 | 8.26 | 151.92 | 10.4% |
| temporal | paper | Ridge | 0.722 | 0.833 | 34.44 | 453.99 | 34.8% |
| temporal | paper | XGBoost | 0.970 | 0.980 | 9.78 | 148.48 | 8.8% |
| temporal | crop only | Crop median | 0.852 | 0.798 | 25.39 | 331.51 | 35.5% |
| temporal | forecast | Ridge | 0.784 | 0.840 | 31.58 | 399.94 | 33.7% |
| temporal | forecast | XGBoost | 0.975 | 0.937 | 9.23 | 134.96 | 14.7% |

*paper*: the published inputs, including Production (leaks the target).
*forecast*: Crop, Season, State, Crop_Year, Area, Annual_Rainfall — known before harvest.
80% prediction interval coverage on the temporal test: **79.1%** (half-width 0.206 on log scale, calibrated on 2012–2014).
