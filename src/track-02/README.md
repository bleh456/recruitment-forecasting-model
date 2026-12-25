# Track 2 — Forecasting Model Development

**Branch:** `feature/forecasting-models`

## Member 1 — Statistical time-series (completed)

Baselines (naive, seasonal naive, moving averages 3/6/12), SARIMA and Prophet
fitted on monthly hire counts and evaluated with RMSE, MAE and MAPE (plus WAPE).
Full write-up: [`docs/track2_statistical_models.md`](../../docs/track2_statistical_models.md)

```powershell
pip install -r requirements.txt
python src\track-02\statistical_models.py
```

Runs in about 30 seconds. Options: `--train-start 2011-01-01`, `--val-months 12`,
`--short-horizon 6`, `--future-months 6`, `--ma-windows 3 6 12`.

| File | Purpose |
|---|---|
| `statistical_models.py` | Builds the monthly series, selects and fits models, evaluates, writes outputs |
| `forecast_metrics.py` | Shared `rmse`, `mae`, `mape`, `wape`, and `evaluate` used across both model families |

**Key points for member 2**
- Compare against the `eval_mode == "rolling_1step"` rows (like-for-like with lag-feature ML models).
- MAPE is computed on non-zero months only; use `forecast_metrics.evaluate` for identical definitions.
- The test window is 2014-11 → 2018-07 (45 months); see `data/processed/track2_monthly_hires.csv`.

## Member 2 — ML models & final forecast (completed)

Run the statistical pipeline first to create its shared monthly series and
statistical comparison outputs, then run the ML pipeline:

```powershell
python src\track-02\statistical_models.py
python src\track-02\ml_forecasting.py
```

The ML pipeline aggregates the same chronological split to monthly hires,
creates causal lag/rolling and calendar features, selects Random Forest and
XGBoost parameters by recursive 12-month validation RMSE, integrates monthly
aggregates of eligible causal fields from Track 1's train/test feature CSVs,
then evaluates both with rolling one-step-ahead predictions across the test period. Months before
2011 provide lag history only; they are not used to fit the forecasting
models. The final model is selected by validation RMSE across statistical,
baseline, and ML models (not by test performance).

Detailed methodology and results: [`docs/track2_ml_models.md`](../../docs/track2_ml_models.md)

| File | Purpose |
|---|---|
| `ml_forecasting.py` | Fits/tunes ML models, compares all model families, exports forecasts |
| `data/processed/track2_ml_validation_grid.csv` | Validation scores for RF/XGBoost candidate settings |
| `data/processed/track2_ml_predictions_rolling.csv` | One-step test predictions from RF/XGBoost |
| `data/processed/track2_model_comparison.csv` | Unified validation and rolling-test metrics for all models |
| `data/processed/track2_ml_model_config.json` | Feature definition, selected parameters/model, and windows |
| `data/processed/track2_future_forecast.csv` | 3–6 month forecasts from all models and selected-model forecast |

Current integrated run:

- SARIMA selected by validation RMSE: **2.728**
- XGBoost validation RMSE: **3.023**
- Random Forest validation RMSE: **3.278**
- Random Forest full rolling-test RMSE: **2.838**
- Moving-average 6 full rolling-test RMSE: **2.419**

The checked-in dataset ends in July 2018, so the default six-month forecast is
for August 2018–January 2019. It is an historical project output, not a
current operational forecast.
