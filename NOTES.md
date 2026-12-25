# Notes

Decisions and data problems worth remembering.

## Phase 1: data
- The two Excel sheets repeat the same days (1 to 9 December 2010). They are counted once.
- Rows without a customer ID are kept: they are still demand.
- The incomplete first and last weeks are dropped, leaving exactly two years of full weeks.
- Many products tie for the most complete history. The tie-breaker is the highest median
  weekly demand, measured before the 12 test weeks.
- Known limitation: the cancellation line is removed but the original order stays. The
  clearest case is product 85123A (large order of January 2011, cancelled and re-entered
  in April 2011, so it is counted twice).
- Two years is the minimum for a yearly pattern, so any seasonality result is weak evidence.
- Sales are not always demand: product 85099B almost stops selling for two weeks in August
  2010 and then jumps. Possibly a stock-out, but the data has no stock levels to prove it.

## Phase 2: split and baselines
- All models forecast the 12 test weeks at once, from the end of training. No updates with
  test weeks in between. Every later model must follow the same rule.
- sMAPE: a week where actual and forecast are both 0 counts as 0 error. If only one is 0,
  it counts as 200.
- The test weeks fall in the busy season before Christmas, and there is only one test
  period, so small differences between models could be luck.

## Phase 3: ARIMA
- No yearly SARIMA: training has less than two full years, too little to learn a 52-week
  pattern.
- d comes from the ADF test. p and q (0 to 2) come from the lowest AIC, on training data only.
- ARIMA beats the baselines on average, but its forecasts are almost flat. For four of the
  five products it is about as good as simply predicting the training average.

## Phase 4: XGBoost
- One shared model for all products, recursive forecast. The setup was chosen on three
  12-week validation periods inside the training data, never on the test weeks.
- Important: the ranking is not stable. ARIMA is best in the test period, but on the three
  earlier periods the 4-week moving average is better. Do not claim one best model.
- Prophet (optional) was not tried: less than two years of training data is too little for
  its yearly seasonality.

## Phase 5: comparison and safety stock
- ARIMA has the lowest average error in the test period, but the 4-week average is more
  consistent over time. No model wins for every product.
- Service level (95%) and lead time (4 weeks) are invented example values, not data.
- The standard deviation of the error ignores a forecast that is always too low or too
  high. That is why naive and ARIMA get almost the same safety stock.

## Interview questions I must be able to answer

1. What are trend and seasonality?
2. Why must a time-series split respect time order?
3. Why compare against a naive baseline?
4. What does sMAPE measure and when does it fail?
5. Why did the best model win or lose?
6. How would real spare-parts demand (intermittent, lumpy) change my approach?
