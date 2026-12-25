"""Turn weekly demand into a feature table that only looks at the past."""

import pandas as pd

LAGS = (1, 2, 4, 52)
ROLLING_WINDOWS = (4, 12)


def make_features(weekly):
    """Return one row per product and week, with features and the target.

    All demand features are shifted by at least one week, so the row for a week
    never contains the demand of that week or of any later week:
    - lag_k: demand k weeks earlier
    - mean_k: average demand of the k weeks before
    - week_of_year: known in advance from the calendar
    - product: a category, so one model can treat products differently
    """
    demand = weekly.astype(float).rename_axis(index="week", columns="product")
    columns = {f"lag_{lag}": demand.shift(lag) for lag in LAGS}
    for window in ROLLING_WINDOWS:
        columns[f"mean_{window}"] = demand.shift(1).rolling(window).mean()
    columns["demand"] = demand

    # Each table above has one column per product. stack() turns it into one
    # long column with a row for every week and product.
    features = pd.DataFrame(
        {name: table.stack(future_stack=True) for name, table in columns.items()}
    )
    weeks = features.index.get_level_values("week")
    features["week_of_year"] = weeks.isocalendar().week.to_numpy(dtype=int)
    features["product"] = pd.Categorical(
        features.index.get_level_values("product"), categories=list(weekly.columns)
    )
    return features


def training_table(weekly):
    """Return the feature rows that can be used to train a model.

    The first 12 weeks have no 12-week average and are dropped. lag_52 is
    missing for the first year. We keep those rows, because XGBoost can handle
    missing values, and dropping them would remove more than half of the data.
    """
    features = make_features(weekly)
    needed = [column for column in features.columns if column != "lag_52"]
    return features.dropna(subset=needed)
