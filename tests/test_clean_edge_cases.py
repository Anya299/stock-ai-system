import numpy as np
import pandas as pd
import pytest

from src.clean import (
    remove_duplicate_news,
    find_invalid_ohlc,
    get_exchange_sessions,
    align_prices_to_calendar,
    clean_macro_data,
    clean_news_data,
    flag_price_outliers,
)


def price_frame(dates):
    """Create valid price observations for calendar tests."""
    rows = []

    for i, date in enumerate(dates):
        close = 100.0 + i

        rows.append({
            "Date": pd.Timestamp(date),
            "Open": close,
            "High": close + 2,
            "Low": close - 2,
            "Close": close + 1,
            "Adj Close": close + 1,
            "Volume": 1000,
            "Dividends": 0,
            "Stock Splits": 0,
            "Ticker": "AAPL",
            "Source": "test",
        })

    return pd.DataFrame(rows)


# ---------------------------------------------------------
# DUPLICATE NEWS
# ---------------------------------------------------------

def test_duplicate_news_removal():
    news = pd.DataFrame({
        "id": ["n1", "n2", "n1"],
        "headline": ["Old", "Other", "Updated"],
    })

    cleaned, removed = remove_duplicate_news(news)

    assert removed == 1
    assert not cleaned["id"].duplicated().any()
    assert len(cleaned) == 2


# ---------------------------------------------------------
# OHLC EDGE CASES
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "column,value",
    [
        ("Open", 0),
        ("High", -1),
        ("Low", 0),
        ("Close", -10),
        ("High", 90),
        ("Low", 110),
        ("Close", np.inf),
        ("Open", np.nan),
    ],
)
def test_invalid_ohlc_values_are_detected(column, value):
    data = price_frame(["2026-01-05"])
    data.loc[0, column] = value

    invalid = find_invalid_ohlc(data)

    assert bool(invalid.iloc[0]) is True


def test_valid_ohlc_is_not_flagged():
    data = price_frame(["2026-01-05", "2026-01-06"])

    assert find_invalid_ohlc(data).sum() == 0


# ---------------------------------------------------------
# NYSE CALENDAR
# ---------------------------------------------------------

def test_nyse_calendar_excludes_market_holiday():
    sessions = get_exchange_sessions(
        "2026-01-16",
        "2026-01-21",
    )

    assert pd.Timestamp("2026-01-19") not in sessions
    assert pd.Timestamp("2026-01-16") in sessions
    assert pd.Timestamp("2026-01-20") in sessions


# ---------------------------------------------------------
# SHORT GAP FILLING
# ---------------------------------------------------------

def test_short_gap_is_filled_using_previous_close():
    sessions = pd.bdate_range(
        "2026-01-05",
        periods=5,
    )

    prices = price_frame([
        sessions[0],
        sessions[4],
    ])

    aligned, exceptions, unresolved, filled = (
        align_prices_to_calendar(prices, sessions)
    )

    synthetic = aligned[aligned["is_synthetic"]]

    assert filled == 3
    assert len(synthetic) == 3
    assert unresolved.empty
    assert exceptions.empty

    assert (synthetic["Close"] == 101.0).all()
    assert (synthetic["Volume"] == 0).all()


# ---------------------------------------------------------
# LONG GAP QUARANTINE
# ---------------------------------------------------------

def test_gap_exceeding_three_sessions_is_quarantined():
    sessions = pd.bdate_range(
        "2026-01-05",
        periods=6,
    )

    prices = price_frame([
        sessions[0],
        sessions[5],
    ])

    aligned, _, unresolved, filled = (
        align_prices_to_calendar(prices, sessions)
    )

    assert filled == 0
    assert len(unresolved) == 4
    assert unresolved["quarantine_reason"].str.contains(
        "exceeding three sessions"
    ).all()

    assert aligned["Close"].iloc[1:5].isna().all()


# ---------------------------------------------------------
# GAP WITHOUT PREVIOUS PRICE
# ---------------------------------------------------------

def test_gap_without_previous_price_is_quarantined():
    sessions = pd.bdate_range(
        "2026-01-05",
        periods=4,
    )

    prices = price_frame([
        sessions[2],
    ])

    aligned, _, unresolved, filled = (
        align_prices_to_calendar(prices, sessions)
    )

    assert filled == 1
    assert len(unresolved) == 2

    assert unresolved["quarantine_reason"].str.contains(
        "lacking prior price"
    ).all()


# ---------------------------------------------------------
# NON-TRADING DATE QUARANTINE
# ---------------------------------------------------------

def test_non_trading_date_is_quarantined():
    sessions = pd.to_datetime([
        "2026-01-05",
        "2026-01-06",
    ])

    prices = price_frame([
        "2026-01-05",
        "2026-01-10",
    ])

    aligned, exceptions, unresolved, filled = (
        align_prices_to_calendar(prices, sessions)
    )

    assert len(exceptions) == 1
    assert exceptions.iloc[0]["Date"] == pd.Timestamp(
        "2026-01-10"
    )

    assert len(aligned) == 2
    assert unresolved.empty
    assert filled == 1


# ---------------------------------------------------------
# MACRO CLEANING
# ---------------------------------------------------------

def test_macro_forward_fill_obeys_three_row_limit():
    macro = pd.DataFrame({
        "Date": pd.date_range(
            "2026-01-01",
            periods=6,
        ),
        "DGS10": [
            4.0,
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            4.5,
        ],
        "DGS3MO": [
            4.5,
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            4.2,
        ],
    })

    cleaned = clean_macro_data(macro)

    assert cleaned.loc[1, "DGS10"] == 4.0
    assert cleaned.loc[2, "DGS10"] == 4.0
    assert cleaned.loc[3, "DGS10"] == 4.0
    assert pd.isna(cleaned.loc[4, "DGS10"])

    assert cleaned.loc[1, "DGS3MO"] == 4.5
    assert pd.isna(cleaned.loc[4, "DGS3MO"])


def test_macro_cpi_and_unemployment_are_not_forward_filled():
    macro = pd.DataFrame({
        "Date": pd.date_range(
            "2026-01-01",
            periods=3,
        ),
        "CPIAUCSL": [300.0, np.nan, np.nan],
        "UNRATE": [4.0, np.nan, np.nan],
    })

    cleaned = clean_macro_data(macro)

    assert pd.isna(cleaned.loc[1, "CPIAUCSL"])
    assert pd.isna(cleaned.loc[2, "CPIAUCSL"])

    assert pd.isna(cleaned.loc[1, "UNRATE"])
    assert pd.isna(cleaned.loc[2, "UNRATE"])

    assert not cleaned[
        "macro_publication_dates_verified"
    ].any()


def test_macro_duplicate_dates_are_removed():
    macro = pd.DataFrame({
        "Date": pd.to_datetime([
            "2026-01-02",
            "2026-01-02",
            "2026-01-05",
        ]),
        "DGS10": [4.0, 4.1, 4.2],
    })

    cleaned = clean_macro_data(macro)

    assert not cleaned["Date"].duplicated().any()
    assert len(cleaned) == 2


# ---------------------------------------------------------
# NEWS CLEANING
# ---------------------------------------------------------

def test_company_news_without_ticker_is_removed():
    news = pd.DataFrame({
        "id": [1, 2, 3],
        "news_scope": [
            "company",
            "market",
            "company",
        ],
        "ticker": [
            None,
            None,
            "AAPL",
        ],
    })

    cleaned = clean_news_data(news)

    assert cleaned["id"].tolist() == [2, 3]


def test_market_news_without_ticker_is_retained():
    news = pd.DataFrame({
        "id": [1],
        "news_scope": ["market"],
        "ticker": [None],
    })

    cleaned = clean_news_data(news)

    assert len(cleaned) == 1
    assert pd.isna(cleaned.iloc[0]["ticker"])


def test_invalid_news_timestamp_becomes_nat():
    news = pd.DataFrame({
        "id": [1, 2],
        "published_at_utc": [
            "2026-01-05T10:00:00Z",
            "not-a-valid-date",
        ],
    })

    cleaned = clean_news_data(news)

    assert pd.notna(cleaned.loc[0, "published_at_utc"])
    assert pd.isna(cleaned.loc[1, "published_at_utc"])

    assert isinstance(
        cleaned["published_at_utc"].dtype,
        pd.DatetimeTZDtype,
    )
    assert str(cleaned["published_at_utc"].dtype.tz) == "UTC"


# ---------------------------------------------------------
# OUTLIER EDGE CASES
# ---------------------------------------------------------

def test_outlier_detection_handles_insufficient_history():
    prices = pd.DataFrame({
        "Date": pd.bdate_range(
            "2026-01-01",
            periods=10,
        ),
        "Ticker": ["AAPL"] * 10,
        "Close": [
            100.0,
            101.0,
            100.5,
            102.0,
            101.5,
            103.0,
            102.5,
            104.0,
            103.5,
            105.0,
        ],
    })

    result = flag_price_outliers(prices)

    assert len(result) == len(prices)
    assert not result["is_outlier"].any()


def test_outlier_detection_does_not_modify_input():
    prices = pd.DataFrame({
        "Date": pd.bdate_range(
            "2026-01-01",
            periods=5,
        ),
        "Ticker": ["AAPL"] * 5,
        "Close": [
            100.0,
            101.0,
            102.0,
            103.0,
            104.0,
        ],
    })

    original = prices.copy(deep=True)

    flag_price_outliers(prices)

    pd.testing.assert_frame_equal(
        prices,
        original,
    )

