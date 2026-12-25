# Weekly demand forecasting

Forecasting the weekly demand of 5 products and turning the forecast errors into safety stock.
A learning project, built as a **stand-in for spare-parts demand planning**.

**Main finding:** ARIMA and XGBoost beat a naive forecast on average, but not for every product.
The ranking also changes with the period, and a simple 4-week moving average is the most
consistent method.

## The problem

A planner must decide how much stock to keep. Too little means missing parts, too much means
money lying on a shelf. A good decision needs a forecast **and** an honest idea of how wrong the
forecast can be. This project asks:

1. Can ARIMA or XGBoost forecast the next 12 weeks better than very simple methods?
2. What do the forecast errors mean for safety stock?

## Dataset and its limits

[UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii): 1,067,371
invoice rows of a UK online gift shop, December 2009 to December 2011.

- **It is not spare-parts or aerospace data.** It is a public stand-in.
- The 5 selected products sell almost every week. Real spare parts often have many weeks with
  zero demand, which is harder to forecast.
- After cleaning there are 104 full weeks. Two years is very little for learning a yearly pattern.
- The data shows sales, not true demand. If a product was out of stock, we cannot see it.

Citation: Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5CG6D (licence: CC BY 4.0)

## Method

1. **Clean:** remove days repeated in both Excel sheets, duplicates, cancellations, returns, rows
   without a price, and codes that are not products (postage, fees).
2. **Aggregate:** units per product and week. Weeks without sales count as 0.
3. **Select:** the 5 products with the longest and most complete history. Ties are broken by the
   highest median weekly demand, measured before the test weeks.
4. **Split by time:** the last 12 weeks are the test set. No shuffling. All methods forecast the
   12 weeks at once, from the end of training.
5. **Baselines:** last value, same week last year, and 4-week moving average.
6. **ARIMA:** one model per product. The ADF test chooses the differencing and AIC chooses the
   order, on training weeks only. No yearly SARIMA, because training covers less than two years.
7. **XGBoost:** one shared model with past-only features (lags 1, 2, 4 and 52, averages of 4 and 12
   weeks, week of year). Forecasts are recursive. The setup was chosen on validation periods
   inside the training data.
8. **Metrics:** MAE, RMSE and sMAPE (0 to 200; a week where actual and forecast are both 0 counts
   as no error).

## Results

The tables are written by `python -m src.report` from `reports/metrics.json` and
`reports/validation_mae.csv`. The best value is bold.

<!-- RESULTS START -->
**Average error over the 5 products in the 12 test weeks** (lower is better)

| Model | MAE | RMSE | sMAPE |
|---|---|---|---|
| Naive (last value) | 427.8 | 528.5 | 59.7 |
| Seasonal naive | 610.4 | 826.5 | 61.7 |
| 4-week moving average | 375.5 | 476.3 | 52.8 |
| ARIMA | **336.9** | **429.6** | **46.1** |
| XGBoost | 366.0 | 459.9 | 49.5 |

**MAE per product**, in units per week

| Product | Naive (last value) | Seasonal naive | 4-week moving average | ARIMA | XGBoost |
|---|---|---|---|---|---|
| 21212 | 258.3 | 766.8 | 318.2 | **239.2** | 353.6 |
| 85123A | 355.8 | 665.9 | **345.8** | 392.3 | 361.7 |
| 85099B | 719.4 | 514.5 | 445.1 | 485.7 | **437.3** |
| 84879 | 440.4 | 742.9 | 409.2 | 275.1 | **252.1** |
| 21977 | 364.8 | 362.0 | 359.3 | **292.1** | 425.1 |

**Is the ranking stable?** MAE in three earlier 12-week periods and in the test period

| Model | 3 earlier periods (average) | Test period |
|---|---|---|
| Naive (last value) | 465.7 | 427.8 |
| Seasonal naive | 472.0 | 610.4 |
| 4-week moving average | **350.4** | 375.5 |
| ARIMA | 425.8 | **336.9** |
| XGBoost | 360.7 | 366.0 |
<!-- RESULTS END -->

**What this means**

- ARIMA has the lowest average error in the test period, but it loses to the 4-week average in the
  earlier periods. One good test period is not proof that it is the better method.
- No method wins for every product.
- XGBoost's settings were chosen on the same earlier periods, which gives it a small advantage there.
- All forecasts are almost flat. Many peaks come from single large orders, which past sales do not
  announce.

![Forecasts and actual demand](reports/figures/05_forecasts.png)

![Error of each method per period](reports/figures/05_stability.png)

### Safety stock

> safety stock = z x standard deviation of forecast error x sqrt(lead time)

The service level (95%) and the lead time (4 weeks) are **assumptions**, not data. Both can be
changed in one cell of `notebooks/05_evaluation.ipynb`.

![Safety stock per product](reports/figures/05_safety_stock.png)

The standard deviation ignores a forecast that is always too low or too high. In a rough check, two
of the five products would have run short more often than the service level promises. The notebook
explains why.

## Install and run (Windows PowerShell)

You need Python 3.10 to 3.12 (developed with 3.12). Download the dataset and save it as
`data/online_retail_II.xlsx`. Then:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

Run the notebooks **in this order**, because each one uses files saved by the earlier ones:

```powershell
.\.venv\Scripts\jupyter nbconvert --to notebook --execute --inplace notebooks\01_eda.ipynb
.\.venv\Scripts\jupyter nbconvert --to notebook --execute --inplace notebooks\02_baselines.ipynb
.\.venv\Scripts\jupyter nbconvert --to notebook --execute --inplace notebooks\03_arima.ipynb
.\.venv\Scripts\jupyter nbconvert --to notebook --execute --inplace notebooks\04_xgboost.ipynb
.\.venv\Scripts\jupyter nbconvert --to notebook --execute --inplace notebooks\05_evaluation.ipynb
```

Update the results tables in this README, and run the tests:

```powershell
.\.venv\Scripts\python -m src.report
.\.venv\Scripts\python -m pytest
```

## Project structure

```
notebooks/
  01_eda.ipynb            clean and explore the data
  02_baselines.ipynb      time split and simple forecasts
  03_arima.ipynb          stationarity test and ARIMA
  04_xgboost.ipynb        lag features, XGBoost, stability check
  05_evaluation.ipynb     final comparison and safety stock
src/
  data.py                 load, clean, aggregate, choose products
  split.py                test split and validation periods
  metrics.py              MAE, RMSE, sMAPE, save and load scores
  baselines.py            naive, seasonal naive, moving average
  arima.py                ADF test, order search, forecast
  features.py             lag and rolling features from the past only
  xgb.py                  train XGBoost, recursive forecast
  inventory.py            safety stock formula
  report.py               write the results tables into this README
tests/                    pytest tests
reports/                  scores, saved forecasts and figures
data/                     raw and weekly data (not in git)
models/                   empty: the models train in seconds, so none are saved (not in git)
NOTES.md                  decisions, data problems and interview questions
CLAUDE.md                 working rules of the project
```

## Limitations

- One test period of 12 weeks and only 5 products: small differences can be luck.
- The test weeks fall in the busy season before Christmas, which training covers only once.
- Cancelled orders: the cancellation is removed, but the original order stays. One large order of
  product 85123A is therefore counted twice.
- The safety stock formula assumes independent, normally distributed errors. Our spiky demand does
  not fit this well.

## Future work

- Use more test periods (rolling evaluation) for all methods, and more products.
- Use a longer history, so that a yearly pattern can be learned.
- Try methods made for demand with many zeros, such as Croston or TSB, on real spare-parts data.
- Combine forecasts, for example the average of ARIMA and the 4-week average.
- Forecast a range instead of one number, and use it directly for the safety stock.
