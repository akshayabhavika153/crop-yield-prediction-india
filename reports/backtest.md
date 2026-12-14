# Rolling backtest

For each year, the model is trained on every earlier year and forecasts that year.

| Year | Test rows | XGBoost median % error | Crop median % error |
|---|---:|---:|---:|
| 2008 | 847 | 11.0% | 33.8% |
| 2009 | 865 | 14.0% | 33.4% |
| 2010 | 859 | 13.5% | 33.0% |
| 2011 | 907 | 10.1% | 34.3% |
| 2012 | 894 | 13.6% | 34.8% |
| 2013 | 976 | 12.6% | 34.1% |
| 2014 | 965 | 11.5% | 34.1% |
| 2015 | 998 | 10.9% | 34.8% |
| 2016 | 1036 | 13.4% | 34.4% |
| 2017 | 1070 | 11.0% | 35.0% |
| 2018 | 1063 | 10.9% | 34.0% |
| 2019 | 1079 | 11.3% | 34.5% |

Mean over 12 years: XGBoost **12.0%**, baseline 34.2%. XGBoost was better in 12 of 12 years.
