# Track 2 — Statistical Time-Series Models (Member 1)

**Branch:** `feature/forecasting-models`
**Script:** `src/track-02/statistical_models.py` (metrics: `src/track-02/forecast_metrics.py`)

## 1. Forecasting target

Monthly hiring demand = number of employees hired per calendar month (`DateofHire`
aggregated to month start, zero-filled for months with no hires). Built from
Track 1's chronological split (`data/processed/train.csv`, `test.csv`), cutoff
**2014-11-10**.

| Window | Months | Notes |
|---|---|---|
| Train | 2011-01 → 2014-10 (46) | Pre-2011 history has only 0–4 hires per month (ramp-up), so it is excluded from model fitting (`--train-start` to change). October 2014 is a real zero, because no hires fall between the last train hire and the cutoff. |
| Validation (inside train) | 2013-11 → 2014-10 (12) | Used only to choose SARIMA orders and Prophet parameters. |
| Test | 2014-11 → 2018-07 (45) | Never used for model selection. |

Monthly series exported to `data/processed/track2_monthly_hires.csv`.

## 2. Models

| Model | Description |
|---|---|
| `naive` | Last observed month repeated |
| `seasonal_naive` | Same month one year earlier |
| `moving_avg_3/6/12` | Mean of the last 3 / 6 / 12 months |
| `sarima` | SARIMA(2,0,1)(1,1,1)12, chosen by validation RMSE from a grid of (p,d,q)∈{0–2,0–1,0–2}, (P,D,Q)∈{0–1}, d+D≤1, with stationarity and invertibility enforced. Non-converged fits and fits with exploding intervals are rejected. |
| `prophet` | Additive, yearly Fourier order 5, changepoint_prior_scale 0.5, seasonality_prior_scale 1.0, chosen by validation RMSE from a 32-combination grid. Weekly and daily seasonality are off. |

All forecasts are clipped at 0 (hires cannot be negative). SARIMA and Prophet
also provide 80% prediction intervals.

## 3. Evaluation modes

1. **Multi-step**: one forecast of all 45 test months from the end of train.
   This shows how far ahead the models hold up.
2. **Rolling one-step-ahead**: for each test month, refit on all data up to the
   previous month and predict the next one. Orders and parameters stay fixed.
   **Use this mode when comparing against the ML models**, because Track 1's lag
   and rolling features use actual previous-month hires, which also makes the ML
   models one-step-ahead.

Metrics are RMSE, MAE and MAPE. Many test months have zero hires (27 of 45),
where percentage error is undefined, so **MAPE is computed only on months
with actual > 0**. WAPE (Σ|error| / Σactual) is reported as a zero-safe
alternative. Every metric is reported for the full test period and for the
first 6 months (the business 3–6 month horizon).

## 4. Results

### Validation (12 months, used for selection)

| Model | RMSE | MAE | MAPE % |
|---|---|---|---|
| **sarima** | **2.73** | **2.14** | **40.6** |
| seasonal_naive | 3.45 | 2.58 | 57.5 |
| prophet | 4.09 | 3.42 | 55.9 |
| moving_avg_3 | 4.30 | 3.83 | 45.4 |
| naive | 6.47 | 4.83 | 100.0 |

### Test — rolling one-step-ahead, full 45 months

| Model | RMSE | MAE | MAPE % | WAPE % |
|---|---|---|---|---|
| **moving_avg_6** | **2.42** | 1.66 | 119.1 | 113.1 |
| moving_avg_3 | 2.71 | **1.59** | **108.4** | **108.1** |
| moving_avg_12 | 2.77 | 2.05 | 109.7 | 139.6 |
| naive | 3.19 | 1.71 | 110.3 | 116.7 |
| prophet | 3.42 | 2.14 | 124.8 | 145.8 |
| sarima | 3.48 | 2.26 | 141.1 | 154.2 |
| seasonal_naive | 4.38 | 2.73 | 156.0 | 186.4 |

### Test — first 6 months (2014-11 → 2015-04)

| Model | Multi-step RMSE | Multi-step MAPE % | Rolling RMSE | Rolling MAPE % |
|---|---|---|---|---|
| seasonal_naive | **4.26** | 49.1 | **4.26** | 49.1 |
| sarima | 4.48 | **38.0** | **4.26** | **37.0** |
| moving_avg_6 | 4.68 | 127.2 | 4.63 | 118.7 |
| prophet | 6.33 | 86.8 | 6.87 | 98.3 |

The full table (every model, both modes and both windows) is in
`data/processed/track2_statistical_metrics.csv`.

![Test forecasts](figures/track02/01_test_forecasts.png)
![RMSE by model](figures/track02/02_model_metrics.png)

## 5. Findings

- **Structural break.** Hiring averaged about 5 per month in 2011–2014 and about 8
  per month in Nov 2014 – Mar 2015, then fell to 0–5 per month from April 2015
  (often 0 after 2017). Neither model can predict a drop that has no sign in the
  training data. Both keep forecasting the 2011–2014 seasonal pattern, so
  multi-step errors grow across the test period.
- **Short horizon (3–6 months).** SARIMA has the lowest MAPE (37–38%) and ties
  seasonal naive on rolling RMSE (4.26). It is the best statistical candidate
  for the 3–6 month business horizon.
- **Full period, rolling.** Simple moving averages win (MA-6 RMSE 2.42),
  because they adapt quickly to the lower post-2015 level. Prophet (3.42) and
  SARIMA (3.48) do not beat them over 45 months.
- **Naive multi-step looks good, but this is an artefact.** The last training
  month (Oct 2014) had 0 hires, so the naive model predicts 0 for every month,
  and most test months are close to 0. Its 6-month RMSE (8.10) shows it is not
  useful in practice.
- **MAPE above 100%** on the full test period comes from many months with 1–2
  actual hires, where predicting 3–5 counts as a 150–400% error. Compare models
  on RMSE/MAE, and use MAPE only on the first 6 months, where actuals are larger.

## 6. Hand-off to Track 2 Member 2 (ML models & final forecast)

- Use the `rolling_1step` rows of `track2_statistical_metrics.csv` in the
  Statistical vs ML table (same one-step setting as lag-feature ML models).
- Import `evaluate()` from `src/track-02/forecast_metrics.py` so MAPE and WAPE are
  defined the same way for both families.
- Same test months: 2014-11 → 2018-07 (`track2_monthly_hires.csv`, `split == "test"`).
- The unified comparison and validation-selected all-model forecast are
  documented in [`track2_ml_models.md`](track2_ml_models.md), with outputs
  `data/processed/track2_model_comparison.csv` and
  `data/processed/track2_future_forecast.csv`. The original statistical-only
  forecasts and their 80% intervals remain in
  `data/processed/track2_statistical_future_forecast.csv`.

## 7. Outputs

| File | Contents |
|---|---|
| `data/processed/track2_monthly_hires.csv` | Monthly hire counts with split label |
| `data/processed/track2_statistical_predictions.csv` | Multi-step test predictions + 80% intervals |
| `data/processed/track2_statistical_predictions_rolling.csv` | Rolling one-step test predictions + 80% intervals |
| `data/processed/track2_statistical_metrics.csv` | RMSE / MAE / MAPE / WAPE by model, mode and window |
| `data/processed/track2_statistical_validation_metrics.csv` | Validation scores used for selection |
| `data/processed/track2_sarima_grid_top15.csv` | Top SARIMA candidates |
| `data/processed/track2_prophet_grid_top15.csv` | Top Prophet candidates |
| `data/processed/track2_statistical_model_config.json` | Windows, selected orders and parameters, metric definitions |
| `data/processed/track2_statistical_future_forecast.csv` | 6-month future forecast (SARIMA, Prophet) |
| `docs/figures/track02/*.png` | Forecast and RMSE charts |
