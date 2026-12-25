"""Tests for the time-based split."""

import pandas as pd
import pytest

from src.split import time_split, validation_periods


def make_weekly(n_weeks=30):
    """Return a small table with the numbers 0, 1, 2... as demand."""
    weeks = pd.date_range("2020-01-06", periods=n_weeks, freq="W-MON")
    return pd.DataFrame({"A": range(n_weeks)}, index=weeks)


def test_sizes_are_correct():
    """The default test set has 12 weeks and no week gets lost."""
    train, test = time_split(make_weekly(30))
    assert len(test) == 12
    assert len(train) == 18


def test_no_overlap_and_train_comes_first():
    """No week is in both parts, and all training weeks are earlier."""
    train, test = time_split(make_weekly())
    assert train.index.intersection(test.index).empty
    assert train.index.max() < test.index.min()


def test_order_and_values_are_unchanged():
    """Putting both parts back together gives the original table."""
    weekly = make_weekly()
    pd.testing.assert_frame_equal(pd.concat(time_split(weekly)), weekly, check_freq=False)


def test_unsorted_weeks_are_rejected():
    """Shuffled data must raise an error instead of leaking the future."""
    with pytest.raises(ValueError):
        time_split(make_weekly().sample(frac=1, random_state=42))


@pytest.mark.parametrize("test_weeks", [0, 30, 31])
def test_impossible_sizes_are_rejected(test_weeks):
    """The test set needs at least one week and must leave training data."""
    with pytest.raises(ValueError):
        time_split(make_weekly(30), test_weeks)


def test_validation_periods_stay_in_the_past():
    """Three periods of 12 weeks, each after its own past, ending with training."""
    train, _ = time_split(make_weekly(92 + 12))
    periods = list(validation_periods(train))
    assert [len(past) for past, _ in periods] == [56, 68, 80]
    assert all(len(hidden) == 12 for _, hidden in periods)
    assert all(past.index.max() < hidden.index.min() for past, hidden in periods)
    assert periods[-1][1].index[-1] == train.index[-1]
