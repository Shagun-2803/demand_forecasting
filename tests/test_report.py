"""Test for the markdown tables in the README."""

import pandas as pd

from src.report import to_markdown


def test_lowest_value_is_bold():
    """The best value is bold per column, or per row if asked."""
    table = pd.DataFrame({"A": [1.0, 2.0], "B": [4.0, 5.0]}, index=["x", "y"])
    by_column = to_markdown(table).splitlines()
    assert by_column[2:] == ["| x | **1.0** | **4.0** |", "| y | 2.0 | 5.0 |"]
    by_row = to_markdown(table, lower_is_better_in="rows").splitlines()
    assert by_row[2:] == ["| x | **1.0** | 4.0 |", "| y | **2.0** | 5.0 |"]
