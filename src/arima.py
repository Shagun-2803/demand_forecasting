"""Stationarity test, order search and forecasting with ARIMA.

Every function here receives training data only.
"""

import warnings
from itertools import product as combinations

import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller

ALPHA = 0.05  # usual cut-off for the ADF p-value
MAX_P = 2
MAX_Q = 2


def adf_pvalue(series):
    """Return the p-value of the ADF test (small = looks stationary)."""
    return float(adfuller(series, regression="c", autolag="AIC", result_object=True).pvalue)


def choose_d(series, max_d=1):
    """Return how many times to difference the series: 0 if ADF says stationary."""
    for d in range(max_d):
        if adf_pvalue(series) < ALPHA:
            return d
        series = series.diff().dropna()
    return max_d


def fit_arima(series, order):
    """Fit one ARIMA model. A constant (average level) is included when d = 0."""
    trend = "c" if order[1] == 0 else "n"
    with warnings.catch_warnings():
        # Start-value and convergence warnings are common in a search. We check
        # convergence ourselves in search_orders() instead.
        warnings.simplefilter("ignore")
        return ARIMA(series.astype(float), order=order, trend=trend).fit()


def search_orders(series):
    """Try every p and q from 0 to 2 with a fixed d. Return a table, best AIC first.

    AIC rewards a good fit and punishes extra parameters. It can only compare
    models with the same d, so d is chosen first, with the ADF test. Models
    whose fitting did not converge are left out.
    """
    d = choose_d(series)
    rows = []
    for p, q in combinations(range(MAX_P + 1), range(MAX_Q + 1)):
        result = fit_arima(series, (p, d, q))
        if result.mle_retvals is None or result.mle_retvals.get("converged", True):
            rows.append({"order": (p, d, q), "AIC": result.aic})
    return pd.DataFrame(rows).sort_values("AIC", ignore_index=True)


def forecast_arima(result, test_index, interval=0.80):
    """Forecast the test weeks. Returns a table with forecast, low and high.

    Demand cannot be negative, so all values are cut off at 0.
    """
    prediction = result.get_forecast(steps=len(test_index))
    limits = prediction.conf_int(alpha=1 - interval)
    table = pd.DataFrame(
        {
            "forecast": prediction.predicted_mean.to_numpy(),
            "low": limits.iloc[:, 0].to_numpy(),
            "high": limits.iloc[:, 1].to_numpy(),
        },
        index=test_index,
    )
    return table.clip(lower=0)


def fit_and_forecast(train, weeks):
    """Choose an order, fit and forecast one ARIMA model per product."""
    forecasts = {}
    for product in train.columns:
        order = search_orders(train[product])["order"][0]
        fitted = fit_arima(train[product], order)
        forecasts[product] = forecast_arima(fitted, weeks)["forecast"]
    return pd.DataFrame(forecasts)
