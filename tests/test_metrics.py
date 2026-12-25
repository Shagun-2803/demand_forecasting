"""Tests for the metrics, using small examples worked out by hand."""

import pandas as pd
import pytest

from src.metrics import evaluate, load_metrics, mae, rmse, save_metrics, smape


def test_mae():
    """The misses are 2, 0 and 4, so the mean is 2."""
    assert mae([10, 20, 30], [12, 20, 26]) == pytest.approx(2)


def test_rmse():
    """The misses are 3 and 4: the root of (9 + 16) / 2."""
    assert rmse([0, 0], [3, 4]) == pytest.approx(12.5**0.5)


def test_smape():
    """200 * 50 / (100 + 150) = 40."""
    assert smape([100], [150]) == pytest.approx(40)


def test_smape_handles_zero_demand():
    """Both zero counts as 0, only one zero counts as 200."""
    assert smape([0], [0]) == 0
    assert smape([0], [5]) == 200
    assert smape([0, 0], [0, 5]) == 100


def test_perfect_forecast_scores_zero():
    """All metrics are 0 when the forecast is exactly right."""
    assert mae([1, 2], [1, 2]) == rmse([1, 2], [1, 2]) == smape([1, 2], [1, 2]) == 0


@pytest.mark.parametrize("metric", [mae, rmse, smape])
def test_bad_input_is_rejected(metric):
    """Different lengths, empty input and missing values raise an error."""
    for actual, forecast in [([1, 2], [1]), ([], []), ([1], [float("nan")])]:
        with pytest.raises(ValueError):
            metric(actual, forecast)


def test_saving_a_model_keeps_the_others(tmp_path):
    """Saving a second model does not delete the first one."""
    path = tmp_path / "metrics.json"
    scores = evaluate(pd.DataFrame({"A": [10, 20]}), pd.DataFrame({"A": [12, 20]}))
    save_metrics("first", scores, path)
    save_metrics("second", scores, path)
    table = load_metrics(path)
    assert table.loc[("first", "A"), "MAE"] == table.loc[("second", "A"), "MAE"] == 1
