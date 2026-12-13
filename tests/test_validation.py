import pandas as pd
import pytest

from src.clean import (
    validate_price_schema,
)


def valid_frame():

    return pd.DataFrame({
        "Date": pd.to_datetime([
            "2026-01-02",
            "2026-01-05",
        ]),
        "Ticker": ["AAPL", "AAPL"],
        "Open": [100.0, 101.0],
        "High": [105.0, 106.0],
        "Low": [99.0, 100.0],
        "Close": [104.0, 105.0],
        "is_synthetic": [False, False],
    })


def test_valid_price_schema():

    result = validate_price_schema(valid_frame())

    assert len(result) == 2


def test_missing_ticker_fails_validation():

    data = valid_frame()

    data.loc[0, "Ticker"] = None

    with pytest.raises(Exception):
        validate_price_schema(data)


def test_missing_date_fails_validation():

    data = valid_frame()

    data.loc[0, "Date"] = pd.NaT

    with pytest.raises(Exception):
        validate_price_schema(data)


def test_missing_required_column_fails_validation():

    data = valid_frame().drop(
        columns=["Close"]
    )

    with pytest.raises(Exception):
        validate_price_schema(data)