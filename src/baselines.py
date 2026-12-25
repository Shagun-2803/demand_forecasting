"""Simple forecasts that every real model has to beat."""

import pandas as pd

SEASON = 52  # weeks in a year


def _repeat(values, index):
    """Return a table that repeats one value per product for every week."""
    return pd.DataFrame({product: value for product, value in values.items()}, index=index)


def naive(train, test_index):
    """Forecast every future week with the last training week."""
    return _repeat(train.iloc[-1], test_index)


def moving_average(train, test_index, window=4):
    """Forecast every future week with the mean of the last `window` weeks."""
    return _repeat(train.iloc[-window:].mean(), test_index)


def seasonal_naive(train, test_index, season=SEASON):
    """Forecast each week with the demand 52 weeks earlier.

    Returns None if the training data does not reach back far enough.
    """
    same_week_last_year = test_index - pd.Timedelta(weeks=season)
    if not same_week_last_year.isin(train.index).all():
        return None
    forecast = train.loc[same_week_last_year].copy()
    forecast.index = test_index
    return forecast
