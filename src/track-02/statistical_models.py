"""Track 2 (member 1) - Statistical time-series models for monthly hiring demand.

Pipeline
1. Load Track 1's chronological split (data/processed/train.csv, test.csv).
2. Aggregate hires to a continuous monthly series (zero-filled).
3. Hold out the last 12 training months as a validation window for model
   selection (the test set is never used to choose orders or parameters).
4. Baselines: naive, seasonal naive, moving averages (3/6/12 months).
5. SARIMA: small grid over (p,d,q)(P,D,Q)12, chosen by validation RMSE.
6. Prophet: small grid over changepoint / seasonality priors, chosen by
   validation RMSE.
7. Refit selected models on the full training window, forecast the whole
   test period (multi-step from the train origin), evaluate RMSE/MAE/MAPE.
8. Save predictions, metrics, selected configs, figures, and a 6-month future
   forecast from SARIMA and Prophet refit on train+test (for the final
   Statistical-vs-ML comparison by member 2).

Run from the repo root:
    python src/track-02/statistical_models.py
"""
import argparse
import itertools
import json
import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from forecast_metrics import evaluate  # noqa: E402

warnings.filterwarnings("ignore")
logging.getLogger("prophet").setLevel(logging.ERROR)
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)

REPO = Path(__file__).resolve().parents[2]
PROC = REPO / "data" / "processed"
FIG = REPO / "docs" / "figures" / "track02"
SEASON = 12


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def monthly_counts(df, start, end):
    idx = pd.date_range(start, end, freq="MS")
    s = df.set_index("DateofHire").resample("MS").size()
    return s.reindex(idx, fill_value=0).astype(float).rename("hires")


def load_series(train_start):
    train = pd.read_csv(PROC / "train.csv", parse_dates=["DateofHire"])
    test = pd.read_csv(PROC / "test.csv", parse_dates=["DateofHire"])
    meta = json.loads((PROC / "split_metadata.json").read_text())
    cutoff = pd.Timestamp(meta["cutoff_date"])

    test_start = cutoff.to_period("M").to_timestamp()           # 2014-11-01
    train_end = test_start - pd.offsets.MonthBegin(1)           # 2014-10-01
    test_end = test["DateofHire"].max().to_period("M").to_timestamp()

    # Sanity: no train hire falls inside the first test month.
    assert train["DateofHire"].max() < test_start, "train hires leak into test month"

    y_train = monthly_counts(train, train_start, train_end)
    y_test = monthly_counts(test, test_start, test_end)
    full_hist = monthly_counts(train, train["DateofHire"].min().to_period("M").to_timestamp(), train_end)
    return y_train, y_test, full_hist, cutoff


# ----------------------------------------------------------------------------
# Baselines (multi-step from the forecast origin)
# ----------------------------------------------------------------------------
def baseline_forecasts(y_hist, horizon_index, ma_windows):
    h = len(horizon_index)
    out = {"naive": np.repeat(y_hist.iloc[-1], h)}
    last_season = y_hist.iloc[-SEASON:].to_numpy()
    out["seasonal_naive"] = np.resize(last_season, h)
    for w in ma_windows:
        out[f"moving_avg_{w}"] = np.repeat(y_hist.iloc[-w:].mean(), h)
    return {k: pd.Series(v, index=horizon_index) for k, v in out.items()}


# ----------------------------------------------------------------------------
# SARIMA
# ----------------------------------------------------------------------------
def fit_sarima(y, order, seasonal_order):
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    d, D = order[1], seasonal_order[1]
    trend = "c" if d + D == 0 else "n"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SARIMAX(y, order=order, seasonal_order=seasonal_order, trend=trend,
                        enforce_stationarity=True, enforce_invertibility=True)
        return model.fit(disp=False, maxiter=200)


def sarima_forecast(res, horizon_index, alpha=0.2):
    fc = res.get_forecast(steps=len(horizon_index))
    mean = pd.Series(fc.predicted_mean.to_numpy(), index=horizon_index)
    ci = fc.conf_int(alpha=alpha)
    lower = pd.Series(ci.iloc[:, 0].to_numpy(), index=horizon_index)
    upper = pd.Series(ci.iloc[:, 1].to_numpy(), index=horizon_index)
    return mean, lower, upper


def select_sarima(y_fit, y_val):
    rows = []
    grid = itertools.product([0, 1, 2], [0, 1], [0, 1, 2], [0, 1], [0, 1], [0, 1])
    for p, d, q, P, D, Q in grid:
        if d + D > 1:            # avoid over-differencing a short series
            continue
        order, sorder = (p, d, q), (P, D, Q, SEASON)
        try:
            res = fit_sarima(y_fit, order, sorder)
            pred, lo, hi = sarima_forecast(res, y_val.index)
            # Reject non-converged or degenerate fits (exploding intervals).
            if not res.mle_retvals.get("converged", True) or not np.isfinite(res.aic):
                continue
            if (hi - lo).max() > 10 * max(y_fit.max(), 1):
                continue
            m = evaluate(y_val, pred.clip(lower=0))
            rows.append({"order": order, "seasonal_order": sorder, "aic": res.aic,
                         "val_rmse": m["rmse"], "val_mae": m["mae"]})
        except Exception:
            continue
    tbl = pd.DataFrame(rows).sort_values(["val_rmse", "aic"]).reset_index(drop=True)
    return tbl


# ----------------------------------------------------------------------------
# Prophet
# ----------------------------------------------------------------------------
def fit_prophet(y, params):
    from prophet import Prophet

    m = Prophet(yearly_seasonality=params["yearly_fourier"], weekly_seasonality=False,
                daily_seasonality=False, interval_width=0.8,
                changepoint_prior_scale=params["changepoint_prior_scale"],
                seasonality_prior_scale=params["seasonality_prior_scale"],
                seasonality_mode=params["seasonality_mode"])
    m.fit(pd.DataFrame({"ds": y.index, "y": y.to_numpy()}))
    return m


def prophet_forecast(model, horizon_index):
    fc = model.predict(pd.DataFrame({"ds": horizon_index}))
    s = lambda c: pd.Series(fc[c].to_numpy(), index=horizon_index)  # noqa: E731
    return s("yhat"), s("yhat_lower"), s("yhat_upper")


def select_prophet(y_fit, y_val):
    rows = []
    grid = itertools.product([0.01, 0.05, 0.1, 0.5], [1.0, 10.0], ["additive", "multiplicative"], [3, 5])
    for cps, sps, mode, fourier in grid:
        params = {"changepoint_prior_scale": cps, "seasonality_prior_scale": sps,
                  "seasonality_mode": mode, "yearly_fourier": fourier}
        try:
            pred, _, _ = prophet_forecast(fit_prophet(y_fit, params), y_val.index)
            m = evaluate(y_val, pred.clip(lower=0))
            rows.append({**params, "val_rmse": m["rmse"], "val_mae": m["mae"]})
        except Exception:
            continue
    return pd.DataFrame(rows).sort_values(["val_rmse", "val_mae"]).reset_index(drop=True)


# ----------------------------------------------------------------------------
# Rolling-origin one-step-ahead evaluation
# ----------------------------------------------------------------------------
def rolling_one_step(y_train, y_test, sarima_cfg, prophet_params, ma_windows):
    """For each test month t, refit on all data up to t-1 and predict t.

    This matches how the ML models are evaluated with Track 1 lag features
    (which use actual previous-month hires), so the Statistical vs ML
    comparison is like-for-like. Model orders/params stay fixed (selected on
    validation only); only the parameters are re-estimated.
    """
    rows = []
    history = y_train.copy()
    for t, actual in y_test.items():
        idx = pd.DatetimeIndex([t])
        row = {"month": t, "actual": actual}
        for name, pred in baseline_forecasts(history, idx, ma_windows).items():
            row[name] = float(pred.iloc[0])
        m, lo, hi = sarima_forecast(fit_sarima(history, *sarima_cfg), idx)
        row.update(sarima=max(m.iloc[0], 0), sarima_lower=max(lo.iloc[0], 0), sarima_upper=max(hi.iloc[0], 0))
        m, lo, hi = prophet_forecast(fit_prophet(history, prophet_params), idx)
        row.update(prophet=max(m.iloc[0], 0), prophet_lower=max(lo.iloc[0], 0), prophet_upper=max(hi.iloc[0], 0))
        rows.append(row)
        history = pd.concat([history, pd.Series([actual], index=idx)])
        history.index.freq = "MS"
    return pd.DataFrame(rows).set_index("month")


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_forecasts(y_train, y_test, preds, best_baseline, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 4.8), dpi=150)
    _style(ax)
    ax.plot(y_train.index, y_train, color=INK2, lw=1.5, label="Actual (train)")
    ax.plot(y_test.index, y_test, color=INK, lw=2, label="Actual (test)")
    ax.fill_between(y_test.index, preds["sarima_lower"], preds["sarima_upper"],
                    color=SERIES[0], alpha=0.12, lw=0)
    ax.fill_between(y_test.index, preds["prophet_lower"], preds["prophet_upper"],
                    color=SERIES[1], alpha=0.12, lw=0)
    ax.plot(y_test.index, preds["sarima"], color=SERIES[0], lw=2, label="SARIMA (80% interval)")
    ax.plot(y_test.index, preds["prophet"], color=SERIES[1], lw=2, label="Prophet (80% interval)")
    ax.plot(y_test.index, preds[best_baseline], color=SERIES[2], lw=2, ls="--",
            label=f"Best baseline: {best_baseline.replace('_', ' ')}")
    ax.axvline(y_test.index[0], color=INK2, lw=1, ls=":")
    ax.text(y_test.index[0], ax.get_ylim()[1] * 0.97, "  test starts", color=INK2, fontsize=9, va="top")
    ax.set_ylabel("Hires per month", color=INK2, fontsize=10)
    ax.set_title("Monthly hires: statistical forecasts vs actual (test period)",
                 loc="left", color=INK, fontsize=12)
    ax.legend(frameon=False, fontsize=9, loc="upper right", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_metrics(metrics, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=150)
    panels = [("multi_step", "Multi-step (whole test period from train end)"),
              ("rolling_1step", "Rolling one-step-ahead")]
    for ax, (mode, title) in zip(axes, panels):
        full = metrics[(metrics.window == "full_test") & (metrics.eval_mode == mode)].sort_values("rmse")
        col = "rmse"
        _style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.barh(full["model"], full[col], color=SERIES[0], height=0.6)
        for y, v in enumerate(full[col]):
            ax.text(v, y, f" {v:.2f}", va="center", fontsize=9, color=INK)
        ax.set_title(f"Test RMSE - {title}", loc="left", color=INK, fontsize=10)
        ax.set_xlabel("RMSE (hires per month, lower is better)", color=INK2, fontsize=9)
        ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-start", default="2011-01-01",
                    help="First month used for modelling (pre-2011 hiring is near-zero).")
    ap.add_argument("--val-months", type=int, default=12)
    ap.add_argument("--short-horizon", type=int, default=6)
    ap.add_argument("--future-months", type=int, default=6)
    ap.add_argument("--ma-windows", type=int, nargs="+", default=[3, 6, 12])
    args = ap.parse_args()

    FIG.mkdir(parents=True, exist_ok=True)
    y_train, y_test, full_hist, cutoff = load_series(args.train_start)
    print(f"Train {y_train.index[0]:%Y-%m}..{y_train.index[-1]:%Y-%m} ({len(y_train)} m), "
          f"test {y_test.index[0]:%Y-%m}..{y_test.index[-1]:%Y-%m} ({len(y_test)} m)")

    # Monthly series export (useful for member 2)
    series = pd.concat([
        pd.DataFrame({"month": full_hist.index, "hires": full_hist.values, "split": "train_pre_window"}),
        pd.DataFrame({"month": y_test.index, "hires": y_test.values, "split": "test"}),
    ])
    series.loc[(series["split"] == "train_pre_window") & (series["month"] >= y_train.index[0]), "split"] = "train"
    series.to_csv(PROC / "track2_monthly_hires.csv", index=False, date_format="%Y-%m-%d")

    # Validation split inside train
    y_fit, y_val = y_train.iloc[:-args.val_months], y_train.iloc[-args.val_months:]

    print("Selecting SARIMA ...")
    sar_tbl = select_sarima(y_fit, y_val)
    best_s = sar_tbl.iloc[0]
    print(f"  best SARIMA{best_s['order']}x{best_s['seasonal_order']} val RMSE={best_s['val_rmse']:.3f}")

    print("Selecting Prophet ...")
    pro_tbl = select_prophet(y_fit, y_val)
    best_p = pro_tbl.iloc[0]
    p_params = {k: best_p[k] for k in ["changepoint_prior_scale", "seasonality_prior_scale",
                                       "seasonality_mode", "yearly_fourier"]}
    p_params = {"changepoint_prior_scale": float(p_params["changepoint_prior_scale"]),
                "seasonality_prior_scale": float(p_params["seasonality_prior_scale"]),
                "seasonality_mode": str(p_params["seasonality_mode"]),
                "yearly_fourier": int(p_params["yearly_fourier"])}
    print(f"  best Prophet {p_params} val RMSE={best_p['val_rmse']:.3f}")

    # Baseline validation scores (for reference)
    val_rows = []
    for name, pred in baseline_forecasts(y_fit, y_val.index, args.ma_windows).items():
        val_rows.append({"model": name, **evaluate(y_val, pred)})
    val_rows.append({"model": "sarima", **evaluate(y_val, sarima_forecast(
        fit_sarima(y_fit, tuple(best_s["order"]), tuple(best_s["seasonal_order"])), y_val.index)[0].clip(lower=0))})
    val_rows.append({"model": "prophet", **evaluate(y_val, prophet_forecast(
        fit_prophet(y_fit, p_params), y_val.index)[0].clip(lower=0))})
    val_metrics = pd.DataFrame(val_rows)

    # Refit on full train window, forecast the test period
    preds = pd.DataFrame(index=y_test.index)
    preds["actual"] = y_test
    for name, pred in baseline_forecasts(y_train, y_test.index, args.ma_windows).items():
        preds[name] = pred
    s_res = fit_sarima(y_train, tuple(best_s["order"]), tuple(best_s["seasonal_order"]))
    m, lo, hi = sarima_forecast(s_res, y_test.index)
    preds["sarima"], preds["sarima_lower"], preds["sarima_upper"] = m.clip(lower=0), lo.clip(lower=0), hi.clip(lower=0)
    m, lo, hi = prophet_forecast(fit_prophet(y_train, p_params), y_test.index)
    preds["prophet"], preds["prophet_lower"], preds["prophet_upper"] = m.clip(lower=0), lo.clip(lower=0), hi.clip(lower=0)

    print("Rolling one-step-ahead evaluation over the test period ...")
    sarima_cfg = (tuple(best_s["order"]), tuple(best_s["seasonal_order"]))
    roll = rolling_one_step(y_train, y_test, sarima_cfg, p_params, args.ma_windows)

    model_cols = list(baseline_forecasts(y_train, y_test.index[:1], args.ma_windows).keys()) + ["sarima", "prophet"]
    rows = []
    for mode, frame in [("multi_step", preds), ("rolling_1step", roll)]:
        for name in model_cols:
            for window, sl in [("full_test", slice(None)), (f"first_{args.short_horizon}m", slice(0, args.short_horizon))]:
                rows.append({"eval_mode": mode, "model": name,
                             "family": "baseline" if name not in ("sarima", "prophet") else "statistical",
                             "window": window, **evaluate(frame["actual"].iloc[sl], frame[name].iloc[sl])})
    metrics = pd.DataFrame(rows)
    for c in ["rmse", "mae", "mape", "wape"]:
        metrics[c] = metrics[c].round(3)

    out_pred = preds.reset_index().rename(columns={"index": "month"})
    out_pred.round(3).to_csv(PROC / "track2_statistical_predictions.csv", index=False, date_format="%Y-%m-%d")
    roll.reset_index().round(3).to_csv(PROC / "track2_statistical_predictions_rolling.csv", index=False,
                                       date_format="%Y-%m-%d")
    metrics.to_csv(PROC / "track2_statistical_metrics.csv", index=False)
    val_metrics.round(3).to_csv(PROC / "track2_statistical_validation_metrics.csv", index=False)
    sar_tbl.head(15).round(3).to_csv(PROC / "track2_sarima_grid_top15.csv", index=False)
    pro_tbl.head(15).round(3).to_csv(PROC / "track2_prophet_grid_top15.csv", index=False)

    # Future forecast: refit on train window + test (all observed data), forecast ahead
    y_all = pd.concat([y_train, y_test])
    fut_idx = pd.date_range(y_all.index[-1] + pd.offsets.MonthBegin(1), periods=args.future_months, freq="MS")
    fut = pd.DataFrame(index=fut_idx)
    m, lo, hi = sarima_forecast(fit_sarima(y_all, tuple(best_s["order"]), tuple(best_s["seasonal_order"])), fut_idx)
    fut["sarima"], fut["sarima_lower"], fut["sarima_upper"] = m.clip(lower=0), lo.clip(lower=0), hi.clip(lower=0)
    m, lo, hi = prophet_forecast(fit_prophet(y_all, p_params), fut_idx)
    fut["prophet"], fut["prophet_lower"], fut["prophet_upper"] = m.clip(lower=0), lo.clip(lower=0), hi.clip(lower=0)
    fut.reset_index().rename(columns={"index": "month"}).round(3).to_csv(
        PROC / "track2_statistical_future_forecast.csv", index=False, date_format="%Y-%m-%d")

    mm = metrics[(metrics.eval_mode == "multi_step") & (metrics.window == "full_test")]
    best_baseline = mm[mm.family == "baseline"].sort_values("rmse").iloc[0]["model"]
    config = {
        "target": "monthly hire count (DateofHire aggregated to month start)",
        "split_cutoff_date": str(cutoff.date()),
        "train_window": [f"{y_train.index[0]:%Y-%m}", f"{y_train.index[-1]:%Y-%m}"],
        "validation_window": [f"{y_val.index[0]:%Y-%m}", f"{y_val.index[-1]:%Y-%m}"],
        "test_window": [f"{y_test.index[0]:%Y-%m}", f"{y_test.index[-1]:%Y-%m}"],
        "eval_modes": {
            "multi_step": "one forecast of the whole test period from the end of train",
            "rolling_1step": "refit monthly on all data up to t-1, predict t (comparable with ML lag-feature models)",
        },
        "sarima": {"order": list(best_s["order"]), "seasonal_order": list(best_s["seasonal_order"]),
                   "val_rmse": round(float(best_s["val_rmse"]), 3), "train_aic": round(float(s_res.aic), 2)},
        "prophet": {**p_params, "val_rmse": round(float(best_p["val_rmse"]), 3)},
        "ma_windows": args.ma_windows,
        "best_baseline_full_test": best_baseline,
        "mape_definition": "computed on months with actual > 0 only; WAPE also reported",
        "predictions_clipped_at_zero": True,
    }
    (PROC / "track2_statistical_model_config.json").write_text(json.dumps(config, indent=2))

    plot_forecasts(y_train, y_test, preds, best_baseline, FIG / "01_test_forecasts.png")
    plot_metrics(metrics, FIG / "02_model_metrics.png")

    print("\nTest metrics:")
    print(metrics.to_string(index=False))
    print("\nFuture forecast:")
    print(fut.round(2).to_string())


if __name__ == "__main__":
    main()
