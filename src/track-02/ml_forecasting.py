"""Track 2 (member 2) - lag-feature ML models for monthly hiring demand.

Run after statistical_models.py so the shared monthly series and statistical
evaluation outputs are available:
    python src/track-02/ml_forecasting.py
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from forecast_metrics import evaluate  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
PROC = REPO / "data" / "processed"
MODEL_START = pd.Timestamp("2011-01-01")
LAGS = (1, 2, 3, 6, 12)
ROLLING_WINDOWS = (3, 6, 12)
SEED = 42
TRACK1_FEATURE_COLUMNS = (
    "hires_prior_30d",
    "hires_prior_90d",
    "hires_prior_365d",
    "cumulative_prior_hires",
    "days_since_prev_hire",
    "hire_month_sin",
    "hire_month_cos",
)


def build_track1_monthly_features(monthly_index):
    """Aggregate Track 1 causal features, then shift them strictly into the past."""
    frames = []
    for filename in ("train_features.csv", "test_features.csv"):
        frame = pd.read_csv(PROC / filename, parse_dates=["DateofHire"])
        frames.append(frame)
    features = pd.concat(frames, ignore_index=True)
    features["month"] = features["DateofHire"].dt.to_period("M").dt.to_timestamp()

    available = [column for column in TRACK1_FEATURE_COLUMNS if column in features]
    if not available:
        raise ValueError("Track 1 feature files contain none of the expected causal features.")

    monthly = (
        features.groupby("month")[available]
        .mean()
        .reindex(monthly_index, fill_value=np.nan)
    )
    monthly = monthly.shift(1)
    monthly = monthly.fillna(0.0)
    monthly.columns = [f"track1_{column}" for column in monthly.columns]
    return monthly


def load_inputs():
    monthly = pd.read_csv(PROC / "track2_monthly_hires.csv", parse_dates=["month"])
    monthly = monthly.set_index("month")["hires"].astype(float).asfreq("MS", fill_value=0)
    stats_metrics = pd.read_csv(PROC / "track2_statistical_metrics.csv")
    validation_metrics = pd.read_csv(PROC / "track2_statistical_validation_metrics.csv")
    statistical_future = pd.read_csv(
        PROC / "track2_statistical_future_forecast.csv", parse_dates=["month"]
    )
    config = json.loads((PROC / "track2_statistical_model_config.json").read_text(encoding="utf-8"))
    split = json.loads((PROC / "split_metadata.json").read_text(encoding="utf-8"))

    cutoff = pd.Timestamp(split["cutoff_date"])
    test_start = cutoff.to_period("M").to_timestamp()
    train_end = test_start - pd.offsets.MonthBegin(1)
    test_end = pd.Timestamp(split["test_date_range"]["end"]).to_period("M").to_timestamp()
    train = monthly.loc[MODEL_START:train_end]
    test = monthly.loc[test_start:test_end]
    if train.empty or test.empty or train.index.max() >= test.index.min():
        raise ValueError("Monthly series does not match the chronological split.")
    if not test.index.equals(pd.date_range(test.index[0], test.index[-1], freq="MS")):
        raise ValueError("Test monthly series must be continuous and zero-filled.")
    validation_start, validation_end = (
        pd.Timestamp(f"{month}-01") for month in config["validation_window"]
    )
    validation = train.loc[validation_start:validation_end]
    if validation.empty or validation.index[0] != validation_start or validation.index[-1] != validation_end:
        raise ValueError("Configured validation window does not match the monthly training series.")
    track1_monthly = build_track1_monthly_features(monthly.index)
    return (
        monthly,
        track1_monthly,
        train,
        validation,
        test,
        stats_metrics,
        validation_metrics,
        statistical_future,
        config,
    )


def feature_row(history, month, track1_monthly):
    """Create predictors using only hire counts observed before ``month``."""
    row = {}
    for lag in LAGS:
        row[f"lag_{lag}"] = float(history.iloc[-lag]) if len(history) >= lag else 0.0
    for window in ROLLING_WINDOWS:
        values = history.iloc[-window:]
        row[f"rolling_mean_{window}"] = float(values.mean()) if len(values) else 0.0
        row[f"rolling_std_{window}"] = float(values.std(ddof=0)) if len(values) else 0.0
    row["month_sin"] = float(np.sin(2 * np.pi * month.month / 12))
    row["month_cos"] = float(np.cos(2 * np.pi * month.month / 12))
    row["year_index"] = float((month.year - MODEL_START.year) + (month.month - 1) / 12)
    if month in track1_monthly.index:
        for column, value in track1_monthly.loc[month].items():
            row[column] = float(value) if pd.notna(value) else 0.0
    return row


def supervised_frame(history, target, track1_monthly):
    rows = []
    for month in target.index:
        prior = history.loc[: month - pd.offsets.MonthBegin(1)]
        rows.append(feature_row(prior, month, track1_monthly))
    return pd.DataFrame(rows, index=target.index), target.astype(float)


def parameter_grids():
    rf = [
        {"n_estimators": 300, "max_depth": None, "min_samples_leaf": leaf, "max_features": features}
        for leaf in (1, 3)
        for features in (1.0, "sqrt")
    ]
    xgb = [
        {"n_estimators": estimators, "max_depth": depth, "learning_rate": rate}
        for estimators in (100, 300)
        for depth in (1, 2)
        for rate in (0.03, 0.1)
    ]
    return {"random_forest": rf, "xgboost": xgb}


def make_model(name, params):
    if name == "random_forest":
        return RandomForestRegressor(
            **params, random_state=SEED, n_jobs=1, criterion="squared_error"
        )
    try:
        from xgboost import XGBRegressor
    except ImportError as exc:
        raise ImportError("XGBoost is required; install the project requirements.txt.") from exc
    return XGBRegressor(
        **params,
        objective="reg:squarederror",
        eval_metric="rmse",
        random_state=SEED,
        n_jobs=1,
        verbosity=0,
    )


def recursive_forecast(name, params, history, horizon, track1_monthly):
    """Forecast recursively, adding predictions (never actual future values) to history."""
    history = history.astype(float).copy()
    fit_y = history.loc[MODEL_START:]
    x_fit, y_fit = supervised_frame(history, fit_y, track1_monthly)
    model = make_model(name, params).fit(x_fit, y_fit)
    predictions = []
    for month in horizon:
        x = pd.DataFrame([feature_row(history, month, track1_monthly)], columns=x_fit.columns)
        prediction = max(float(model.predict(x)[0]), 0.0)
        predictions.append(prediction)
        history.loc[month] = prediction
    return pd.Series(predictions, index=horizon, dtype=float)


def fit_predict_one(name, params, history, month, track1_monthly):
    fit_y = history.loc[MODEL_START:].astype(float)
    x_fit, y_fit = supervised_frame(history, fit_y, track1_monthly)
    model = make_model(name, params).fit(x_fit, y_fit)
    x_next = pd.DataFrame([feature_row(history, month, track1_monthly)], columns=x_fit.columns)
    return max(float(model.predict(x_next)[0]), 0.0)


def validation_score(name, params, history, validation, track1_monthly):
    prediction = recursive_forecast(name, params, history, validation.index, track1_monthly)
    return evaluate(validation, prediction)


def select_models(history, validation, track1_monthly):
    selected = {}
    selection_rows = []
    for name, grid in parameter_grids().items():
        candidates = []
        for params in grid:
            metrics = validation_score(name, params, history, validation, track1_monthly)
            row = {"model": name, **params, **metrics}
            candidates.append(row)
            selection_rows.append(row)
        best = min(candidates, key=lambda row: (row["rmse"], row["mae"]))
        selected[name] = {key: best[key] for key in grid[0]}
        print(f"Selected {name}: {selected[name]} (validation RMSE={best['rmse']:.3f})")
    return selected, pd.DataFrame(selection_rows).sort_values(["model", "rmse", "mae"])


def rolling_test_predictions(y_train, y_test, selected, track1_monthly):
    history = y_train.copy()
    rows = []
    for month, actual in y_test.items():
        row = {"month": month, "actual": float(actual)}
        for name, params in selected.items():
            row[name] = fit_predict_one(name, params, history, month, track1_monthly)
        rows.append(row)
        history.loc[month] = float(actual)
    return pd.DataFrame(rows).set_index("month")


def build_comparison(stats_metrics, stats_validation, ml_predictions, ml_validation):
    rows = []
    validation_lookup = stats_validation.set_index("model")
    test = stats_metrics[stats_metrics["eval_mode"] == "rolling_1step"]
    for model in test["model"].unique():
        full = test[(test["model"] == model) & (test["window"] == "full_test")].iloc[0]
        short = test[(test["model"] == model) & (test["window"] == "first_6m")].iloc[0]
        val = validation_lookup.loc[model]
        rows.append({
            "model": model,
            "family": "baseline" if model in {"naive", "seasonal_naive"} or model.startswith("moving_avg_") else "statistical",
            "validation_rmse": val["rmse"],
            "validation_mae": val["mae"],
            "validation_mape": val["mape"],
            "test_rolling_rmse": full["rmse"],
            "test_rolling_mae": full["mae"],
            "test_rolling_mape": full["mape"],
            "test_rolling_wape": full["wape"],
            "test_first_6m_rmse": short["rmse"],
            "test_first_6m_mae": short["mae"],
            "test_first_6m_mape": short["mape"],
            "test_first_6m_wape": short["wape"],
        })
    for model, val in ml_validation.items():
        rows.append({
            "model": model,
            "family": "machine_learning",
            "validation_rmse": val["rmse"],
            "validation_mae": val["mae"],
            "validation_mape": val["mape"],
            **{
                f"test_rolling_{metric}": evaluate(ml_predictions["actual"], ml_predictions[model])[metric]
                for metric in ("rmse", "mae", "mape", "wape")
            },
            **{
                f"test_first_6m_{metric}": evaluate(
                    ml_predictions["actual"].iloc[:6], ml_predictions[model].iloc[:6]
                )[metric]
                for metric in ("rmse", "mae", "mape", "wape")
            },
        })
    return pd.DataFrame(rows).sort_values(["validation_rmse", "test_rolling_rmse"]).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--future-months", type=int, default=6)
    args = parser.parse_args()
    if args.future_months < 3 or args.future_months > 6:
        parser.error("--future-months must be between 3 and 6")

    (
        monthly,
        track1_monthly,
        train,
        validation,
        test,
        stats_metrics,
        stats_validation,
        stats_future,
        config,
    ) = load_inputs()
    fit_history = monthly.loc[: validation.index[0] - pd.offsets.MonthBegin(1)]
    if len(train.loc[: validation.index[0] - pd.offsets.MonthBegin(1)]) < 12:
        raise ValueError("At least 12 training months must precede validation.")
    selected, tuning = select_models(fit_history, validation, track1_monthly)
    ml_validation = {
        model: validation_score(model, params, fit_history, validation, track1_monthly)
        for model, params in selected.items()
    }

    test_history = monthly.loc[: train.index[-1]]
    predictions = rolling_test_predictions(test_history, test, selected, track1_monthly)
    predictions.round(3).to_csv(PROC / "track2_ml_predictions_rolling.csv", date_format="%Y-%m-%d")
    tuning.round(3).to_csv(PROC / "track2_ml_validation_grid.csv", index=False)

    comparison = build_comparison(stats_metrics, stats_validation, predictions, ml_validation)
    best_model = comparison.iloc[0]["model"]
    comparison["selected_by_validation"] = comparison["model"] == best_model
    comparison.round(3).to_csv(PROC / "track2_model_comparison.csv", index=False)

    y_all = monthly.loc[MODEL_START:]
    model_history = monthly.loc[: y_all.index[-1]]
    future_index = pd.date_range(y_all.index[-1] + pd.offsets.MonthBegin(1),
                                 periods=args.future_months, freq="MS")
    track1_future = track1_monthly.reindex(track1_monthly.index.union(future_index)).ffill()
    future = pd.DataFrame(index=future_index)
    for model in ("naive", "seasonal_naive", "moving_avg_3", "moving_avg_6", "moving_avg_12"):
        history = y_all.copy()
        values = []
        for month in future_index:
            if model == "naive":
                value = history.iloc[-1]
            elif model == "seasonal_naive":
                value = history.iloc[-12] if len(history) >= 12 else history.iloc[-1]
            else:
                window = int(model.rsplit("_", 1)[1])
                value = history.iloc[-window:].mean()
            values.append(float(value))
            history.loc[month] = max(float(value), 0.0)
        future[model] = values
    for model, params in selected.items():
        future[model] = recursive_forecast(
            model, params, model_history, future_index, track1_future
        )
    for model in ("sarima", "prophet"):
        if model not in stats_future:
            raise ValueError(f"{model} future predictions missing from statistical output.")
        future[model] = stats_future.set_index("month")[model].reindex(future_index).to_numpy()
    if future.isna().any().any():
        raise ValueError("One or more future model forecasts are missing.")
    future.insert(0, "month", future.index)
    future["selected_model"] = best_model
    future["selected_forecast"] = future[best_model]
    numeric_columns = future.select_dtypes(include="number").columns
    future[numeric_columns] = future[numeric_columns].round(3)
    future.to_csv(PROC / "track2_future_forecast.csv", index=False, date_format="%Y-%m-%d")

    model_config = {
        "target": "monthly hire count",
        "split_cutoff_date": config["split_cutoff_date"],
        "train_window": config["train_window"],
        "validation_window": config["validation_window"],
        "test_window": config["test_window"],
        "features": {
            "lags": list(LAGS),
            "rolling_windows": list(ROLLING_WINDOWS),
            "calendar": ["month_sin", "month_cos", "year_index"],
            "causality": "Lagged counts and rolling statistics use only months strictly before the prediction month.",
            "warmup": "Months before 2011 are used only for causal lag/rolling feature context, not model fitting.",
            "track1_integration": {
                "source_files": ["train_features.csv", "test_features.csv"],
                "columns": list(TRACK1_FEATURE_COLUMNS),
                "aggregation": "Monthly mean of Track 1 causal employee-level features.",
                "timing": "Monthly Track 1 aggregates are shifted one month before use; future values are forward-filled from the latest observed month.",
            },
        },
        "selected_parameters": selected,
        "selected_model": best_model,
        "selection_rule": "Lowest recursive 12-month validation RMSE across all statistical, baseline, and ML models.",
        "test_evaluation": "Rolling one-step ahead; test actual counts are added to history only after that month's predictions.",
        "future_horizon_months": args.future_months,
        "future_predictions_clipped_at_zero": True,
    }
    (PROC / "track2_ml_model_config.json").write_text(json.dumps(model_config, indent=2), encoding="utf-8")
    print("\nComparison (sorted by validation RMSE):")
    print(comparison[["model", "validation_rmse", "test_rolling_rmse", "test_first_6m_rmse"]].round(3).to_string(index=False))
    print(f"\nSelected model: {best_model}")
    print(f"Future forecast saved to {PROC / 'track2_future_forecast.csv'}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=FutureWarning)
    main()
