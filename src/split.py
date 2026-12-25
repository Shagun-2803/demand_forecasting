"""Split weekly demand into training and test data by time."""

from src.data import TEST_WEEKS


def time_split(weekly, test_weeks=TEST_WEEKS):
    """Return (train, test), where test is the last `test_weeks` rows.

    The rows must already be in time order. Nothing is shuffled, so every
    training week comes before every test week.
    """
    if not weekly.index.is_monotonic_increasing or not weekly.index.is_unique:
        raise ValueError("Weeks must be unique and sorted from oldest to newest.")
    if not 0 < test_weeks < len(weekly):
        raise ValueError("test_weeks must be at least 1 and leave some training data.")
    return weekly.iloc[:-test_weeks], weekly.iloc[-test_weeks:]


def validation_periods(train, n_periods=3, horizon=TEST_WEEKS):
    """Yield (past, hidden) pairs taken from the training data only.

    Each pair copies the real test: hide 12 weeks and keep only the weeks
    before them. The hidden parts are the last 3 x 12 training weeks.
    """
    for period in range(n_periods, 0, -1):
        start = len(train) - period * horizon
        yield train.iloc[:start], train.iloc[start:start + horizon]
