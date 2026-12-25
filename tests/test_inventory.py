"""Tests for the safety stock formula, using examples worked out by hand."""

import pytest

from src.inventory import safety_stock, z_value


def test_known_z_values():
    """Standard values from any normal distribution table."""
    assert z_value(0.5) == pytest.approx(0)
    assert z_value(0.95) == pytest.approx(1.645, abs=0.001)
    assert z_value(0.99) == pytest.approx(2.326, abs=0.001)


def test_safety_stock_example():
    """1.645 x 100 x sqrt(4) = 329, rounded up."""
    assert safety_stock(100, 0.95, 4) == 329


def test_four_times_the_lead_time_doubles_the_stock():
    """The lead time is under a square root."""
    assert safety_stock(1000, 0.95, 4) == pytest.approx(2 * safety_stock(1000, 0.95, 1), abs=1)


def test_perfect_forecast_needs_no_safety_stock():
    """No error means no buffer."""
    assert safety_stock(0, 0.95, 4) == 0


@pytest.mark.parametrize("values", [(100, 1.0, 4), (100, 0.2, 4), (100, 0.95, 0), (-1, 0.95, 4)])
def test_impossible_inputs_are_rejected(values):
    """100% service, negative errors or no lead time make no sense here."""
    with pytest.raises(ValueError):
        safety_stock(*values)
