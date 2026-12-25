"""Load, clean and aggregate the UCI Online Retail II data to weekly demand."""

from pathlib import Path

import pandas as pd

SEED = 42
TEST_WEEKS = 12
N_PRODUCTS = 5

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIGURES_DIR = ROOT / "reports" / "figures"
RAW_FILE = DATA_DIR / "online_retail_II.xlsx"
RAW_CACHE = DATA_DIR / "raw_cache.pkl"
WEEKLY_FILE = DATA_DIR / "weekly_demand.csv"

# A normal product code is 5 digits, sometimes followed by letters (85123A).
# Codes such as POST, DOT, M or BANK CHARGES are fees and adjustments.
PRODUCT_CODE_PATTERN = r"\d{5}[A-Z]*"


def load_raw():
    """Return all rows of both Excel sheets, with a 'sheet' column.

    Reading the Excel file is slow, so the result is cached in data/.
    The cache is rebuilt if the Excel file is newer.
    """
    if RAW_CACHE.exists() and RAW_CACHE.stat().st_mtime > RAW_FILE.stat().st_mtime:
        return pd.read_pickle(RAW_CACHE)
    sheets = pd.read_excel(
        RAW_FILE, sheet_name=None, dtype={"Invoice": str, "StockCode": str}
    )
    raw = pd.concat(sheets, names=["sheet"]).reset_index(level="sheet")
    raw = raw.reset_index(drop=True)
    raw.to_pickle(RAW_CACHE)
    return raw


def clean_sales(raw):
    """Keep only real product sales.

    Returns (sales, log), where log is a table showing how many rows each
    rule removed. The rules are applied in order, from top to bottom.
    """
    sales = raw.copy()
    sales["StockCode"] = sales["StockCode"].str.strip().str.upper()
    log = [("Raw rows", 0, len(sales))]

    def keep(mask, rule):
        """Keep the rows where mask is True and record how many were removed."""
        nonlocal sales
        removed = int((~mask).sum())
        sales = sales[mask]
        log.append((rule, removed, len(sales)))

    # The two sheets share some days. Keep those days from the later sheet only.
    first_sheet, second_sheet = sales["sheet"].unique()
    second_start = sales.loc[sales["sheet"] == second_sheet, "InvoiceDate"].min()
    in_overlap = (sales["sheet"] == first_sheet) & (sales["InvoiceDate"] >= second_start)
    keep(~in_overlap, "Days repeated in both sheets")

    keep(~sales.duplicated(), "Exact duplicate rows")
    keep(sales["StockCode"].notna(), "Missing product ID")
    keep(~sales["Invoice"].str.startswith("C"), "Cancellations (invoice starts with C)")
    keep(sales["Quantity"] > 0, "Returns and stock corrections (quantity <= 0)")
    keep(sales["Price"] > 0, "Not a sale (price <= 0)")
    keep(
        sales["StockCode"].str.fullmatch(PRODUCT_CODE_PATTERN),
        "Not a product (postage, fees, vouchers...)",
    )
    log = pd.DataFrame(log, columns=["rule", "rows removed", "rows left"])
    return sales.drop(columns="sheet"), log


def weekly_demand(sales):
    """Return units sold per week (rows) and product (columns).

    Weeks run Monday to Sunday and are labelled by their Monday. Weeks without
    sales become 0. The first and last weeks are dropped if the data does not
    cover all 7 days, because a part-week would look like a false drop.
    """
    day = sales["InvoiceDate"].dt.normalize()
    week = day - pd.to_timedelta(day.dt.dayofweek, unit="D")
    weekly = sales.groupby([week.rename("week"), "StockCode"])["Quantity"].sum()
    weekly = weekly.unstack("StockCode").asfreq("W-MON").fillna(0)

    week_end = weekly.index + pd.Timedelta(days=6)
    is_full = (weekly.index >= day.min()) & (week_end <= day.max())
    return weekly[is_full].astype(int)


def rank_products(weekly, test_weeks=TEST_WEEKS):
    """Rank products by how long and complete their history is.

    Only the weeks before the test period are used, so the choice of products
    does not peek at the weeks we later try to forecast. Sort order:
    1. longest history (weeks since the first sale)
    2. most weeks with at least one sale
    3. highest median weekly demand (tie-breaker; one huge order cannot win it)
    """
    past = weekly.iloc[:-test_weeks]
    has_sale = past > 0
    past = past.loc[:, has_sale.any()]
    has_sale = has_sale[past.columns]
    ranking = pd.DataFrame(
        {
            "history_weeks": (has_sale.cumsum() > 0).sum(),
            "weeks_with_sales": has_sale.sum(),
            "median_weekly_units": past.median(),
        }
    )
    return ranking.sort_values(list(ranking.columns), ascending=False)


def product_names(sales):
    """Return the most common description of each product code."""
    text = sales.dropna(subset=["Description"])
    names = text.groupby("StockCode")["Description"].agg(lambda x: x.mode().iloc[0])
    return names.str.split().str.join(" ")


def describe_series(weekly):
    """Return simple numbers that describe the shape of each product's demand."""
    is_autumn = weekly.index.month.isin([9, 10, 11])
    first_year, second_year = weekly.iloc[:52], weekly.iloc[52:104]
    return pd.DataFrame(
        {
            "mean": weekly.mean(),
            "median": weekly.median(),
            "max": weekly.max(),
            "zero_weeks": (weekly == 0).sum(),
            "variation (std/mean)": weekly.std() / weekly.mean(),
            "peak (max/median)": weekly.max() / weekly.median(),
            "Sep-Nov vs rest": weekly[is_autumn].mean() / weekly[~is_autumn].mean(),
            "year 2 vs year 1": second_year.mean() / first_year.mean(),
        }
    )


def load_weekly():
    """Load the weekly demand of the selected products saved by notebook 01."""
    weekly = pd.read_csv(WEEKLY_FILE, index_col="week", parse_dates=True)
    return weekly.asfreq("W-MON")


def year_to_year_correlation(weekly):
    """Compare each week of year 1 with the same week of year 2 (52 weeks later).

    Near 1: the yearly pattern repeats. Near 0: it does not.
    """
    first_year = weekly.iloc[:52].reset_index(drop=True)
    second_year = weekly.iloc[52:104].reset_index(drop=True)
    return first_year.corrwith(second_year)


def label_series(stats):
    """Give each product a plain label from the describe_series() table.

    The cut-offs are simple rules of thumb, not statistical tests:
    seasonal = Sep-Nov demand is at least 30% above the rest of the year,
    spiky    = the biggest week is more than 5 times a typical (median) week,
    stable   = neither of the two.
    """
    labels = {}
    for product, row in stats.iterrows():
        words = []
        if row["Sep-Nov vs rest"] >= 1.3:
            words.append("seasonal")
        if row["peak (max/median)"] > 5:
            words.append("spiky")
        labels[product] = " + ".join(words) or "stable"
    return pd.Series(labels, name="label")
