# What drives the forecasts

Mean absolute contribution of each input to the predicted log-yield on the test years (XGBoost tree contributions; one-hot columns summed back to their input). 0.10 is roughly a 10% change in the forecast.

| Input | Mean |contribution| |
|---|---|
| Crop | 0.600 |
| State | 0.113 |
| Crop_Year | 0.081 |
| Area | 0.067 |
| Season | 0.043 |
| Annual_Rainfall | 0.028 |
