"""Print the final results and copy them into README.md.

Run from the project folder: python -m src.report
The numbers are read from the saved result files, never typed by hand.
"""

import pandas as pd

from src.data import ROOT
from src.metrics import load_metrics

README = ROOT / "README.md"
VALIDATION_FILE = ROOT / "reports" / "validation_mae.csv"
START, END = "<!-- RESULTS START -->", "<!-- RESULTS END -->"
NAMES = {
    "naive": "Naive (last value)",
    "seasonal_naive": "Seasonal naive",
    "moving_average_4": "4-week moving average",
    "arima": "ARIMA",
    "xgboost": "XGBoost",
}


def to_markdown(table, lower_is_better_in="columns"):
    """Return a table as markdown text, with the lowest value in bold.

    lower_is_better_in: look for the lowest value within "columns" or "rows".
    """
    lowest = table.min() if lower_is_better_in == "columns" else table.min(axis=1)
    lines = [
        "| " + " | ".join([table.index.name or "", *table.columns]) + " |",
        "|---" * (len(table.columns) + 1) + "|",
    ]
    for name, row in table.iterrows():
        cells = []
        for column, value in row.items():
            best = lowest[column] if lower_is_better_in == "columns" else lowest[name]
            cells.append(f"**{value:.1f}**" if value == best else f"{value:.1f}")
        lines.append("| " + " | ".join([str(name), *cells]) + " |")
    return "\n".join(lines)


def results_text():
    """Build the results section from metrics.json and validation_mae.csv."""
    scores = load_metrics().loc[list(NAMES)]
    average = scores.groupby(level="model").mean().loc[list(NAMES)].rename(index=NAMES)
    average.index.name = "Model"

    products = scores["MAE"].unstack("model")[list(NAMES)].rename(columns=NAMES)
    products = products.loc[scores.loc["naive"].index]
    products.index.name = "Product"

    periods = pd.read_csv(VALIDATION_FILE, index_col="model").loc[list(NAMES)]
    periods = periods[["average of 3", "test period"]].rename(index=NAMES)
    periods.columns = ["3 earlier periods (average)", "Test period"]
    periods.index.name = "Model"

    return "\n\n".join([
        "**Average error over the 5 products in the 12 test weeks** (lower is better)",
        to_markdown(average),
        "**MAE per product**, in units per week",
        to_markdown(products, lower_is_better_in="rows"),
        "**Is the ranking stable?** MAE in three earlier 12-week periods and in the test period",
        to_markdown(periods),
    ])


def update_readme():
    """Replace the text between the two markers in README.md."""
    text = README.read_text(encoding="utf-8")
    before, rest = text.split(START)
    after = rest.split(END)[1]
    README.write_text(f"{before}{START}\n{results_text()}\n{END}{after}", encoding="utf-8")


if __name__ == "__main__":
    print(results_text())
    update_readme()
    print(f"\nUpdated {README.name}")
