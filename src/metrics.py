"""Forecast error metrics, and saving them to reports/metrics.json."""

import json

import numpy as np
import pandas as pd

from src.data import ROOT
from src.split import validation_periods

METRICS_FILE = ROOT / "reports" / "metrics.json"


def _to_arrays(actual, forecast):
    """Return both inputs as float arrays, after checking they are usable."""
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    if actual.shape != forecast.shape or actual.size == 0:
        raise ValueError("actual and forecast must have the same, non-zero length.")
    if np.isnan(actual).any() or np.isnan(forecast).any():
        raise ValueError("actual and forecast must not contain missing values.")
    return actual, forecast


def mae(actual, forecast):
    """Mean absolute error: the average size of the miss, in units."""
    actual, forecast = _to_arrays(actual, forecast)
    return float(np.mean(np.abs(actual - forecast)))


def rmse(actual, forecast):
    """Root mean squared error: like MAE, but big misses count more."""
    actual, forecast = _to_arrays(actual, forecast)
    return float(np.sqrt(np.mean((actual - forecast) ** 2)))


def smape(actual, forecast):
    """Symmetric mean absolute percentage error, from 0 (perfect) to 200 (worst).

    For each week: 200 * |actual - forecast| / (|actual| + |forecast|).

    Zero demand: if actual and forecast are both 0, the formula is 0/0. The
    forecast was perfect, so we count that week as 0 error. If only one of them
    is 0, the week gets the maximum of 200, however small the miss was.
    """
    actual, forecast = _to_arrays(actual, forecast)
    miss = np.abs(actual - forecast)
    size = np.abs(actual) + np.abs(forecast)
    per_week = np.divide(200 * miss, size, out=np.zeros_like(miss), where=size > 0)
    return float(np.mean(per_week))


def evaluate(actual, forecast):
    """Return MAE, RMSE and sMAPE for each product (column) as a table."""
    forecast = forecast.loc[actual.index, actual.columns]
    return pd.DataFrame(
        {
            product: {
                "MAE": mae(actual[product], forecast[product]),
                "RMSE": rmse(actual[product], forecast[product]),
                "sMAPE": smape(actual[product], forecast[product]),
            }
            for product in actual.columns
        }
    ).T


def validation_mae(train, forecast_function):
    """Return the MAE of a forecasting method in each validation period.

    forecast_function(past, weeks) must return a table with one row per week
    and one column per product. MAE is averaged over the products.
    """
    return [
        float(evaluate(hidden, forecast_function(past, hidden.index))["MAE"].mean())
        for past, hidden in validation_periods(train)
    ]


def save_metrics(model_name, scores, path=METRICS_FILE):
    """Add or replace one model's scores in the JSON file. Other models stay."""
    results = json.loads(path.read_text()) if path.exists() else {}
    results[model_name] = scores.to_dict(orient="index")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2))


def load_metrics(path=METRICS_FILE):
    """Return all saved scores as one table with model, product and metrics."""
    results = json.loads(path.read_text())
    tables = {model: pd.DataFrame(scores).T for model, scores in results.items()}
    return pd.concat(tables, names=["model", "product"])
