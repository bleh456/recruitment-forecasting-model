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
| `forecast_metrics.py` | Shared `rmse`, `mae`, `mape`, `wape`, `evaluate`, **to be reused by the ML models** |

**Key points for member 2**
- Compare against the `eval_mode == "rolling_1step"` rows (like-for-like with lag-feature ML models).
- MAPE is computed on non-zero months only; use `forecast_metrics.evaluate` for identical definitions.
- The test window is 2014-11 → 2018-07 (45 months); see `data/processed/track2_monthly_hires.csv`.

## Member 2 — ML models & final forecast

_To be added: XGBoost / Random Forest, Statistical vs ML comparison table, best model, 3–6 month forecast CSV._
