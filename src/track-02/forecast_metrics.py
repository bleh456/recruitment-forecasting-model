"""Shared forecast evaluation metrics for Track 2.

Both Track 2 members should import these functions so the Statistical and ML
results in the final comparison table use identical definitions.

    from forecast_metrics import evaluate
    evaluate(y_true, y_pred)  # -> dict(rmse, mae, mape, wape, n_months, n_nonzero)

MAPE note: monthly hire counts contain zero months, where percentage error is
undefined. MAPE is therefore computed on months with actual > 0 only, and WAPE
(sum|error| / sum actual) is reported alongside it as a zero-safe percentage.
"""
import numpy as np


def rmse(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.mean(np.abs(y_true - y_pred)))


def mape(y_true, y_pred):
    """Mean absolute percentage error (%) over months where actual > 0."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    mask = y_true > 0
    if not mask.any():
        return float("nan")
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def wape(y_true, y_pred):
    """Weighted absolute percentage error (%) = sum|error| / sum(actual)."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    denom = np.sum(np.abs(y_true))
    return float(np.sum(np.abs(y_true - y_pred)) / denom * 100) if denom > 0 else float("nan")


def evaluate(y_true, y_pred):
    y_true = np.asarray(y_true, float)
    return {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "mape": mape(y_true, y_pred),
        "wape": wape(y_true, y_pred),
        "n_months": int(len(y_true)),
        "n_nonzero": int((y_true > 0).sum()),
    }
