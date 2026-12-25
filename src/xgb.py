"""Train XGBoost on lag features and forecast several weeks ahead."""

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from src.data import SEED
from src.features import LAGS, make_features, training_table
from src.metrics import validation_mae


def train_xgb(train, products=None, **settings):
    """Train one XGBoost model on the given products (default: all of them)."""
    table = training_table(train)
    if products is not None:
        table = table[table["product"].isin(products)]
    model = XGBRegressor(
        enable_categorical=True, random_state=SEED, n_jobs=1, **settings
    )
    return model.fit(table.drop(columns="demand"), table["demand"])


def forecast_recursive(models, train, weeks):
    """Forecast the given weeks one by one, starting right after training.

    `models` is a list of (model, products) pairs: which model forecasts which
    products. Each forecast is added to the history and used as if it were real
    demand for the next week.
    Real test demand is never used: this function does not even receive it.
    Negative forecasts are cut off at 0.
    """
    history = train.astype(float)
    look_back = max(LAGS) + 1  # the oldest week a feature needs, plus this week
    for week in weeks:
        history.loc[week] = np.nan  # the demand of this week is unknown
        rows = make_features(history.iloc[-look_back:]).loc[[week]].drop(columns="demand")
        for model, products in models:
            group = rows[rows["product"].isin(products)]
            history.loc[week, list(group["product"])] = model.predict(group).clip(min=0)
    return history.loc[weeks]


def fit_and_forecast(train, weeks, one_model=True, **settings):
    """Forecast with one model for all products, or with one model per product."""
    if one_model:
        models = [(train_xgb(train, **settings), list(train.columns))]
    else:
        models = [(train_xgb(train, [p], **settings), [p]) for p in train.columns]
    return forecast_recursive(models, train, weeks)


def score_setup(train, one_model, **settings):
    """Return the average validation MAE of one setup, using training weeks only."""
    scores = validation_mae(
        train, lambda past, weeks: fit_and_forecast(past, weeks, one_model, **settings)
    )
    return float(np.mean(scores))
