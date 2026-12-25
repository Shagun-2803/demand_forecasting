"""Tests for the ARIMA helpers. The random numbers are only test inputs."""

import numpy as np
import pandas as pd

from src.arima import choose_d, fit_arima, forecast_arima, search_orders


def make_noise(n=90, level=100.0, scale=10.0):
    """Return a stationary series: random values around a fixed level."""
    weeks = pd.date_range("2020-01-06", periods=n, freq="W-MON")
    return pd.Series(np.random.default_rng(42).normal(level, scale, n), index=weeks)


def future_weeks(series, n=12):
    """Return the n weeks that follow a series."""
    return pd.date_range(series.index[-1], periods=n + 1, freq="W-MON")[1:]


def test_choose_d():
    """Noise around a level needs no differencing, a random walk needs one."""
    noise = make_noise()
    assert choose_d(noise) == 0
    assert choose_d((noise - 100).cumsum()) == 1


def test_search_is_sorted_and_uses_one_d():
    """AIC values are only comparable between models with the same d."""
    table = search_orders(make_noise())
    assert table["AIC"].is_monotonic_increasing
    assert table["order"].str[1].nunique() == 1


def test_forecast_shape_and_limits():
    """One forecast per test week, never negative, and inside its range."""
    series = make_noise(level=5).clip(lower=0)
    weeks = future_weeks(series)
    table = forecast_arima(fit_arima(series, (0, 0, 0)), weeks)
    assert table.index.equals(weeks)
    assert (table >= 0).all().all()
    assert (table["low"] <= table["forecast"]).all()
    assert (table["forecast"] <= table["high"]).all()


def test_order_000_forecasts_the_average():
    """ARIMA(0,0,0) with a constant simply predicts the training average."""
    series = make_noise()
    table = forecast_arima(fit_arima(series, (0, 0, 0)), future_weeks(series))
    assert np.allclose(table["forecast"], series.mean(), rtol=1e-3)
