import numpy as np
import pandas as pd

from src.features import (
    calculate_stock_features,
    nyse_turn_of_month_flags,
    chronological_split,
    make_sequences,
    FEATURE_REGISTRY,
)


def sample_prices(n=260):
    dates = pd.bdate_range("2020-01-01", periods=n)
    close = 100 * np.exp(np.cumsum(np.full(n, 0.001)))

    return pd.DataFrame({
        "Date": dates,
        "Ticker": "TEST",
        "Open": close * 0.999,
        "High": close * 1.01,
        "Low": close * 0.99,
        "Close": close,
        "Adj Close": close,
        "Volume": np.arange(n) + 1000,
    })


def test_target_is_next_session_adjusted_log_return():
    FEATURE_REGISTRY.clear()
    df = calculate_stock_features(sample_prices())

    expected = np.log(
        df["Adj Close"].shift(-1) / df["Adj Close"]
    )

    pd.testing.assert_series_equal(
        df["target"], expected, check_names=False
    )


def test_feature_values_do_not_depend_on_future_prices():
    FEATURE_REGISTRY.clear()
    original = sample_prices()
    changed = original.copy()

    cutoff = 220

    # Deliberately corrupt every observation after the cutoff.
    changed.loc[cutoff + 1:, "Open"] *= 1.5
    changed.loc[cutoff + 1:, "High"] *= 1.5
    changed.loc[cutoff + 1:, "Low"] *= 1.5
    changed.loc[cutoff + 1:, "Close"] *= 1.5
    changed.loc[cutoff + 1:, "Adj Close"] *= 1.5
    changed.loc[cutoff + 1:, "Volume"] *= 2

    FEATURE_REGISTRY.clear()
    a = calculate_stock_features(original)

    FEATURE_REGISTRY.clear()
    b = calculate_stock_features(changed)

    feature_names = [
        "log_return_1d", "log_return_5d",
        "sma_10", "sma_200", "ema_50",
        "macd", "rsi_14", "stochastic_k",
        "atr_14", "bollinger_width_20",
        "volume_zscore_20", "obv",
        "return_lag_1", "target_lag_1",
    ]

    pd.testing.assert_frame_equal(
        a.loc[:cutoff, feature_names],
        b.loc[:cutoff, feature_names],
        check_exact=False,
        rtol=1e-10,
        atol=1e-10,
    )


def test_feature_registry_contains_no_future_shift():
    FEATURE_REGISTRY.clear()
    calculate_stock_features(sample_prices())

    assert FEATURE_REGISTRY
    assert all(
        "shift(-" not in item["formula"]
        for item in FEATURE_REGISTRY
    )


def test_no_future_target_or_target_date_in_features():
    FEATURE_REGISTRY.clear()
    calculate_stock_features(sample_prices())

    names = {item["name"] for item in FEATURE_REGISTRY}

    assert "target" not in names
    assert "target_date" not in names


def test_chronological_split_purges_boundary_targets():
    dates = pd.bdate_range("2020-01-01", periods=100)

    panel = pd.DataFrame({
        "Date": dates,
        "target_date": dates.to_series().shift(-1).values,
        "Ticker": "TEST",
        "target": np.random.default_rng(42).normal(size=100),
    })

    train, val, test = chronological_split(panel)

    assert train["target_date"].max() < val["Date"].min()
    assert val["target_date"].max() < test["Date"].min()


def test_sequences_have_expected_dimensions():
    dates = pd.bdate_range("2020-01-01", periods=80)

    df = pd.DataFrame({
        "Ticker": "TEST",
        "Date": dates,
        "target_date": dates.to_series().shift(-1).values,
        "feature_a": np.arange(80, dtype=float),
        "feature_b": np.arange(80, dtype=float) * 2,
        "target": np.arange(80, dtype=float),
    })

    X, y, metadata = make_sequences(
        df, ["feature_a", "feature_b"], 20
    )

    assert X.shape == (61, 20, 2)
    assert y.shape == (61,)
    assert len(metadata) == 61



def test_turn_of_month_uses_actual_nyse_sessions():
    dates = pd.Series(pd.to_datetime([
        "2021-02-01",  # First NYSE session in February
        "2021-02-15",  # Presidents' Day: market closed
        "2021-02-26",  # Last NYSE session in February
        "2021-03-01",  # First NYSE session in March
        "2021-03-10",  # Partial March data endpoint
    ]))

    actual = nyse_turn_of_month_flags(dates).tolist()

    assert actual == [1, 0, 1, 1, 0]
