import pandas as pd
import pytest

from src.clean import (
    find_invalid_ohlc,
    remove_duplicate_prices,
    get_missing_gap_groups,
    clean_macro_data,
    flag_price_outliers,
)

def sample_prices():

    return pd.DataFrame({
        "Date": pd.to_datetime([
            "2026-01-02",
            "2026-01-05",
            "2026-01-06",
        ]),
        "Ticker": ["AAPL", "AAPL", "AAPL"],
        "Open": [100.0, 101.0, 102.0],
        "High": [105.0, 106.0, 107.0],
        "Low": [99.0, 100.0, 101.0],
        "Close": [104.0, 105.0, 106.0],
    })


def test_duplicate_price_removal():

    data = pd.concat(
        [sample_prices(), sample_prices().iloc[[0]]],
        ignore_index=True,
    )

    cleaned, removed = remove_duplicate_prices(data)

    assert removed == 1
    assert not cleaned.duplicated(
        ["Date", "Ticker"]
    ).any()


def test_invalid_ohlc_detection():

    data = sample_prices()

    data.loc[0, "High"] = 90.0

    invalid = find_invalid_ohlc(data)

    assert invalid.iloc[0]
    assert invalid.sum() == 1


def test_valid_ohlc_detection():

    data = sample_prices()

    invalid = find_invalid_ohlc(data)

    assert invalid.sum() == 0


def test_gap_group_detection():

    sessions = pd.bdate_range(
        start="2026-01-05",
        periods=10,
    )

    missing_dates = sessions[[0, 1, 2, 5, 6]]

    groups = get_missing_gap_groups(
        missing_dates,
        sessions,
    )

    assert len(groups) == 2
    assert len(groups[0]) == 3
    assert len(groups[1]) == 2

def test_gap_group_detection_respects_exchange_sessions():

    sessions = pd.to_datetime([
        "2026-01-16",
        "2026-01-20",
        "2026-01-21",
        "2026-01-22",
    ])

    missing_dates = sessions[[0, 1, 3]]

    groups = get_missing_gap_groups(
        missing_dates,
        sessions,
    )

    assert len(groups) == 2
    assert len(groups[0]) == 2
    assert len(groups[1]) == 1


def test_macro_does_not_backfill():

    data = pd.DataFrame({
        "Date": pd.date_range(
            "2026-01-01",
            periods=4,
        ),
        "DGS10": [None, 4.0, None, 4.2],
        "DGS3MO": [None, 4.5, None, 4.4],
        "CPIAUCSL": [None, 300.0, None, None],
        "UNRATE": [None, 4.0, None, None],
        "Source": ["FRED"] * 4,
    })

    cleaned = clean_macro_data(data)

    # No backward filling at the start.
    assert pd.isna(cleaned.loc[0, "DGS10"])

    # Treasury yield forward-fill is limited.
    assert cleaned.loc[2, "DGS10"] == 4.0

    # CPI and unemployment are not forward-filled.
    assert pd.isna(cleaned.loc[2, "CPIAUCSL"])
    assert pd.isna(cleaned.loc[2, "UNRATE"])


def test_outlier_thresholds_use_only_previous_returns():

    dates = pd.bdate_range(
        start="2025-01-01",
        periods=100,
    )

    prices = pd.DataFrame({
        "Date": dates,
        "Ticker": ["AAPL"] * 100,
        "Close": [
            100.0 + i * 0.1
            for i in range(100)
        ],
    })

    result = flag_price_outliers(prices)

    previous_returns = (
        prices["Close"]
        .pct_change(fill_method=None)
        .iloc[1:-1]
    )

    expected_q1 = (
        previous_returns.iloc[-60:]
        .quantile(0.25)
    )

    expected_q3 = (
        previous_returns.iloc[-60:]
        .quantile(0.75)
    )

    assert result.iloc[-1]["iqr_q1"] == pytest.approx(
        expected_q1
    )

    assert result.iloc[-1]["iqr_q3"] == pytest.approx(
        expected_q3
    )
def test_extreme_price_movement_is_flagged_not_deleted():

    dates = pd.bdate_range(
        start="2025-01-01",
        periods=100,
    )

    closes = [
        100.0 + i * 0.1
        for i in range(99)
    ]

    closes.append(150.0)

    prices = pd.DataFrame({
        "Date": dates,
        "Ticker": ["AAPL"] * 100,
        "Close": closes,
    })

    result = flag_price_outliers(prices)

    assert len(result) == len(prices)

    assert bool(result.iloc[-1]["is_outlier"]) is True

    assert result.iloc[-1]["Close"] == 150.0