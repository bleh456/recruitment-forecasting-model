# Track 2 — ML Models and Final Forecast (Member 2)

**Script:** `src/track-02/ml_forecasting.py`  
**Prerequisite:** run `src/track-02/statistical_models.py` first.

## Forecast design

The target is monthly hires (`DateofHire` aggregated to month start), using the
Track 1 chronological cutoff of **2014-11-10**. The modelling window is
2011-01–2014-10, validation is 2013-11–2014-10, and test is 2014-11–2018-07.
Pre-2011 observations are used only to warm up causal feature history; they are
not model-fitting targets.

Predictors at month *t* use only known months strictly before *t*:

- Hire-count lags: 1, 2, 3, 6, and 12 months.
- Means and standard deviations over prior 3, 6, and 12 months.
- Cyclic month-of-year terms and a numeric year index.
- Monthly aggregates derived from Track 1 `train_features.csv` and
  `test_features.csv`: mean prior 30/90/365-day hire counts,
  cumulative prior hires, days since the prior hire, and cyclic month features.

The Track 1 fields are aggregated by month, shifted one month, and then
included in the ML feature row. Thus, month *t* receives only Track 1 aggregate
information from month *t-1* or earlier. Future Track 1 aggregates are
forward-filled from the latest observed month because no future employee
features exist. Employee-level fields unrelated to causal monthly demand,
termination outcomes, and post-hire timing fields are excluded.

Random Forest and XGBoost candidate settings are selected by recursive
12-month validation RMSE. Validation forecasts use earlier predictions rather
than actual values from within the forecast horizon. On test, both ML models
are refit monthly on the expanding observed history and predict one month
ahead, matching the statistical `rolling_1step` evaluation. Metrics reuse
`forecast_metrics.evaluate`, including MAPE over non-zero actual months and
WAPE.

The final model is selected by the lowest validation RMSE across the baseline,
statistical, and ML models. Test scores are reported for comparison but are not
used to select the winner.

## Results

After integrating the monthly Track 1 causal aggregates, the validation winner
is **SARIMA** (RMSE 2.728 hires/month). **Random Forest** has the lowest
full-test rolling RMSE among ML models (2.838); the best overall full-test
rolling RMSE is moving average 6 (2.419). XGBoost validation RMSE improves to
3.023 and Random Forest to 3.278. This illustrates why the test window is
reported separately from the validation-based final selection.

| Model | Family | Validation RMSE | Rolling test RMSE | First 6 test months RMSE |
|---|---|---:|---:|---:|
| SARIMA | Statistical | 2.728 | 3.483 | 4.261 |
| XGBoost | ML | 3.023 | 3.060 | 3.689 |
| Seasonal naive | Baseline | 3.452 | 4.384 | 4.262 |
| Random Forest | ML | 3.278 | 2.838 | 4.050 |
| Prophet | Statistical | 4.093 | 3.422 | 6.871 |
| Moving average 3 | Baseline | 4.301 | 2.715 | 6.378 |
| Moving average 6 | Baseline | 4.311 | 2.419 | 4.628 |
| Moving average 12 | Baseline | 4.580 | 2.765 | 4.989 |
| Naive | Baseline | 6.468 | 3.194 | 7.979 |

The full comparison (including MAE, MAPE, and WAPE) is in
`data/processed/track2_model_comparison.csv`. The test set contains many zero
hire months, so MAPE is computed only where actual hires are non-zero; use
RMSE/MAE and WAPE alongside it.

## Future forecast and limitations

With the included dataset's last observed month of July 2018, the default
six-month forecast covers August 2018–January 2019. The selected SARIMA point
forecast is 0.000, 0.842, 0.000, 0.417, 0.000, and 1.381 hires for those months.
The output also includes point forecasts from all baselines, SARIMA, Prophet,
Random Forest, and XGBoost, plus `selected_model` and `selected_forecast`.
Forecast values are non-negative, and fractional counts represent model
expectations rather than partial hires.

This is a historical forecast based on the provided dataset, not a forecast
for the current date. The dataset is small and the later test period has a
marked drop in hiring; production use requires refreshed data and renewed
validation.

## Outputs

| File | Contents |
|---|---|
| `data/processed/track2_ml_validation_grid.csv` | Candidate RF/XGBoost settings and validation metrics |
| `data/processed/track2_ml_predictions_rolling.csv` | Actuals and rolling one-step ML test predictions |
| `data/processed/track2_model_comparison.csv` | Validation, full rolling-test, and first-six-month metrics for all models |
| `data/processed/track2_ml_model_config.json` | Windows, feature definitions, selected parameters and winner |
| `data/processed/track2_future_forecast.csv` | 3–6 month forecasts for all models and the selected model |
