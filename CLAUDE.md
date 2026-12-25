# Project rules

Student portfolio project for a Data Science internship: weekly demand forecasting
as a stand-in for spare-parts demand planning.

## Rules
- Python 3.10 to 3.12 (the `.venv` uses 3.12). Libraries: pandas, numpy, scikit-learn,
  statsmodels, xgboost, matplotlib, openpyxl, jupyter, nbconvert, pytest. Prophet only
  if it installs cleanly; otherwise skip it and say so.
- Seed everything with 42. Use pathlib paths (Windows).
- Split by time only: the last 12 weeks are the test set. Never shuffle. Features use
  only past data.
- NEVER invent or hard-code results. Every number in notebooks, README and charts must
  come from code that was actually run. Never generate synthetic data.
- Write for a beginner: a markdown cell before each step (what and why, simple words)
  and a short "What this tells us" note after each chart or result. Every function gets
  a docstring. Simple and readable over clever.

## Way of working
One phase at a time. After each phase: run the code, fix errors, show the real output in
a few lines, explain what to understand, then STOP and wait for the user to say "next".

## Phases
1. **Prepare and explore** (`src/data.py`, `notebooks/01_eda.ipynb`): clean, aggregate to
   weekly demand, fill missing weeks with 0, keep the 5 products with the longest and most
   complete history, plot, decompose, describe each series.
2. **Split and baselines** (`src/split.py`, `src/metrics.py`, `notebooks/02_baselines.ipynb`):
   hold out the last 12 weeks. MAE, RMSE, sMAPE (handle zeros safely, document how).
   Baselines per product: naive, seasonal naive (same week last year, only if enough
   history, otherwise say so), 4-week moving average. Save to `reports/metrics.json`, one
   comparison table. pytest for the split (no overlap, correct size) and the metrics.
3. **ARIMA/SARIMA** (`notebooks/03_arima.ipynb`): explain the ADF test; small, explained
   order search per product on training data only; forecast the 12 held-out weeks; plot
   forecast vs actual with training history; add metrics to the JSON.
4. **XGBoost** (`src/features.py`, `notebooks/04_xgboost.ipynb`): lags 1, 2, 4, 52 (if
   history allows), rolling means (4 and 12 weeks), week of year. Per product or one global
   model: explain the choice. Recursive or direct forecast: explain which and why. No
   leakage. Add metrics to the JSON. Prophet optional.
5. **Comparison and inventory insight** (`notebooks/05_evaluation.ipynb`): one table of all
   models vs baselines per product and on average, forecast vs actual plots, honest
   conclusion. Safety stock = z x std of forecast error x sqrt(lead time), clearly labelled
   ASSUMPTIONS, service level and lead time editable in one config cell.
6. **Docs**: README (problem, dataset and limits, method, results table from
   `metrics.json`, charts, install and run, structure, limitations, future work). NOTES.md:
   "Interview questions I must be able to answer", questions only, no answers. Execute all
   notebooks with `jupyter nbconvert --to notebook --execute --inplace`. Finish by printing
   the final results table, the files created, and anything that needs attention.

## Commands
- Run a notebook: `.venv\Scripts\jupyter-nbconvert --to notebook --execute --inplace notebooks\01_eda.ipynb`
- Run the tests: `.venv\Scripts\python -m pytest`
