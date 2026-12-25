"""Tests for the baseline forecasts."""

import pandas as pd

from src.baselines import moving_average, naive, seasonal_naive
from src.split import time_split


def make_split(n_weeks):
    """Return train and test for demand 0, 1, 2..."""
    weeks = pd.date_range("2020-01-06", periods=n_weeks, freq="W-MON")
    return time_split(pd.DataFrame({"A": range(n_weeks)}, index=weeks))


def test_naive_repeats_last_training_value():
    """Training ends with 87, so every forecast is 87."""
    train, test = make_split(100)
    assert (naive(train, test.index)["A"] == 87).all()


def test_moving_average_uses_last_four_training_weeks():
    """The mean of 84, 85, 86 and 87 is 85.5."""
    train, test = make_split(100)
    assert (moving_average(train, test.index)["A"] == 85.5).all()


def test_seasonal_naive_is_52_weeks_back():
    """Each forecast is the actual value minus 52."""
    train, test = make_split(100)
    assert (seasonal_naive(train, test.index)["A"] == test["A"] - 52).all()


def test_seasonal_naive_needs_enough_history():
    """With 40 weeks there is no 'same week last year'."""
    train, test = make_split(40)
    assert seasonal_naive(train, test.index) is None
