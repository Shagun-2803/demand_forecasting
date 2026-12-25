"""Tests that the features and forecasts never look into the future."""

import numpy as np
import pandas as pd

from src.features import make_features, training_table
from src.xgb import fit_and_forecast, forecast_recursive

SMALL = {"n_estimators": 5, "max_depth": 2}


def make_weekly(n=80):
    """Return two products: A counts 0, 1, 2... and B is ten times A."""
    weeks = pd.date_range("2020-01-06", periods=n, freq="W-MON")
    return pd.DataFrame({"A": np.arange(n), "B": 10 * np.arange(n)}, index=weeks)


def test_feature_values():
    """Check one row by hand: in week 60, A has demand 60."""
    weekly = make_weekly()
    row = make_features(weekly).loc[(weekly.index[60], "A")]
    assert (row["lag_1"], row["lag_2"], row["lag_4"], row["lag_52"]) == (59, 58, 56, 8)
    assert row["mean_4"] == np.mean([56, 57, 58, 59])
    assert row["mean_12"] == np.mean(range(48, 60))
    assert row["demand"] == 60


def test_features_do_not_use_this_week_or_later():
    """Changing demand from week 60 on must not change the features of week 60."""
    weekly = make_weekly()
    changed = weekly.copy()
    changed.iloc[60:] = 99999
    upto = weekly.index[60]
    before = make_features(weekly).drop(columns="demand").loc[:upto]
    after = make_features(changed).drop(columns="demand").loc[:upto]
    pd.testing.assert_frame_equal(before.sort_index(), after.sort_index())


def test_products_do_not_mix():
    """The first week of B has no past, although A comes before it in the table."""
    weekly = make_weekly()
    assert np.isnan(make_features(weekly).loc[(weekly.index[0], "B"), "lag_1"])


def test_training_table_keeps_rows_without_lag_52():
    """Only the first 12 weeks of each product are dropped."""
    assert len(training_table(make_weekly(80))) == 2 * (80 - 12)


def test_recursive_forecast_uses_its_own_forecasts():
    """A fake model that returns lag_1 + 1 must count upwards."""

    class AddOne:
        """Stand-in model: last week's demand plus one."""

        def predict(self, row):
            """Return one more than last week's demand for every row."""
            return row["lag_1"].to_numpy() + 1

    weekly = make_weekly()
    train, weeks = weekly.iloc[:68], weekly.index[68:]
    forecast = forecast_recursive([(AddOne(), ["A", "B"])], train, weeks)
    assert forecast["A"].tolist() == list(range(68, 80))
    pd.testing.assert_frame_equal(train, weekly.iloc[:68])  # input is unchanged


def test_forecast_shape_and_repeatability():
    """Both setups give 12 weeks x 2 products and the same result every time."""
    weekly = make_weekly()
    train, weeks = weekly.iloc[:68], weekly.index[68:]
    for one_model in [True, False]:
        first = fit_and_forecast(train, weeks, one_model, **SMALL)
        second = fit_and_forecast(train, weeks, one_model, **SMALL)
        assert first.shape == (12, 2) and (first >= 0).all().all()
        pd.testing.assert_frame_equal(first, second)
