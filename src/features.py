from __future__ import annotations

from pathlib import Path
import argparse
import json

import joblib
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import yaml

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


PRICE_COLUMNS = [
    "Open", "High", "Low", "Close", "Adj Close", "Volume"
]

MACRO_COLUMNS = [
    "CPIAUCSL", "UNRATE", "DGS10", "DGS3MO"
]

FEATURE_REGISTRY = []


def register(name, family, formula, lookback):
    FEATURE_REGISTRY.append({
        "name": name,
        "family": family,
        "formula": formula,
        "lookback": lookback,
    })


def add_feature(df, name, values, family, formula, lookback):
    df[name] = values
    register(name, family, formula, lookback)


def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / period, min_periods=period, adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / period, min_periods=period, adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))

    rsi = rsi.mask((avg_loss == 0) & (avg_gain > 0), 100)
    rsi = rsi.mask((avg_loss == 0) & (avg_gain == 0), 50)

    return rsi


def calculate_atr(df, period=14):
    # Adjust OHLC prices using the adjusted-close/raw-close ratio.
    adjustment = df["Adj Close"] / df["Close"]

    high = df["High"] * adjustment
    low = df["Low"] * adjustment
    close = df["Adj Close"]
    previous_close = close.shift(1)

    true_range = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    return true_range.ewm(
        alpha=1 / period, min_periods=period, adjust=False
    ).mean()




def nyse_turn_of_month_flags(dates):
    """Flag the first and last actual NYSE sessions of each month."""
    dates = pd.to_datetime(dates).dt.normalize()

    start_date = dates.min().replace(day=1)
    end_date = dates.max() + pd.offsets.MonthEnd(0)

    calendar = mcal.get_calendar("NYSE")
    schedule = calendar.schedule(
        start_date=start_date,
        end_date=end_date,
    )

    sessions = schedule.index
    if sessions.tz is not None:
        sessions = sessions.tz_localize(None)
    sessions = sessions.normalize()

    session_frame = pd.DataFrame({"Date": sessions})
    periods = session_frame["Date"].dt.to_period("M")

    first_sessions = session_frame.groupby(periods)["Date"].min()
    last_sessions = session_frame.groupby(periods)["Date"].max()

    boundary_dates = set(first_sessions.tolist()) | set(last_sessions.tolist())

    return dates.isin(boundary_dates).astype("int8")


def calculate_stock_features(group):
    df = group.sort_values("Date").copy()
    df = df.reset_index(drop=True)

    close = df["Adj Close"]
    returns = np.log(close / close.shift(1))

    # Returns
    add_feature(
        df, "log_return_1d", returns,
        "returns", "log(AdjClose[t] / AdjClose[t-1])", 1
    )

    for period in [5, 10, 21]:
        values = returns.rolling(period, min_periods=period).sum()
        add_feature(
            df, f"log_return_{period}d",
            values, "returns",
            f"sum(log_return_1d, rolling={period})", period
        )

    # Trend
    for period in [10, 20, 50, 200]:
        sma = close.rolling(period, min_periods=period).mean()
        ema = close.ewm(
            span=period, min_periods=period, adjust=False
        ).mean()

        add_feature(
            df, f"sma_{period}", sma,
            "trend", f"rolling_mean(AdjClose, {period})", period
        )

        add_feature(
            df, f"ema_{period}", ema,
            "trend", f"EMA(AdjClose, span={period})", period
        )

        add_feature(
            df, f"price_to_sma_{period}", close / sma,
            "trend", f"AdjClose / SMA_{period}", period
        )

    ema12 = close.ewm(span=12, min_periods=12, adjust=False).mean()
    ema26 = close.ewm(span=26, min_periods=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_signal = macd.ewm(
        span=9, min_periods=9, adjust=False
    ).mean()

    add_feature(
        df, "macd", macd, "trend",
        "EMA_12 - EMA_26", 26
    )

    add_feature(
        df, "macd_signal", macd_signal, "trend",
        "EMA(macd, span=9)", 34
    )

    add_feature(
        df, "macd_histogram", macd - macd_signal, "trend",
        "MACD - MACD_signal", 34
    )

    # Momentum
    add_feature(
        df, "rsi_14", calculate_rsi(close, 14),
        "momentum", "Wilder RSI(14) of AdjClose", 14
    )

    lowest_low = df["Low"].rolling(14, min_periods=14).min()
    highest_high = df["High"].rolling(14, min_periods=14).max()

    # Use adjusted OHLC for the stochastic calculation.
    adjustment = df["Adj Close"] / df["Close"]
    adjusted_low = df["Low"] * adjustment
    adjusted_high = df["High"] * adjustment

    lowest_low = adjusted_low.rolling(14, min_periods=14).min()
    highest_high = adjusted_high.rolling(14, min_periods=14).max()

    denominator = (highest_high - lowest_low).replace(0, np.nan)

    stochastic_k = (
        100 * (close - lowest_low) / denominator
    )

    stochastic_d = stochastic_k.rolling(
        3, min_periods=3
    ).mean()

    add_feature(
        df, "stochastic_k", stochastic_k,
        "momentum", "14-session stochastic %K", 14
    )

    add_feature(
        df, "stochastic_d", stochastic_d,
        "momentum", "3-session SMA of stochastic %K", 16
    )

    roc = close.pct_change(10) * 100

    add_feature(
        df, "roc_10", roc, "momentum",
        "100 * (AdjClose[t] / AdjClose[t-10] - 1)", 10
    )

    # Volatility
    rolling_std = returns.rolling(
        21, min_periods=21
    ).std()

    add_feature(
        df, "rolling_volatility_21",
        rolling_std, "volatility",
        "std(log_return_1d, rolling=21)", 21
    )

    atr = calculate_atr(df, 14)

    add_feature(
        df, "atr_14", atr, "volatility",
        "Wilder ATR(14) using adjusted OHLC", 14
    )

    add_feature(
        df, "atr_pct", atr / close,
        "volatility", "ATR_14 / AdjClose", 14
    )

    bb_mid = close.rolling(20, min_periods=20).mean()
    bb_std = close.rolling(20, min_periods=20).std()

    bb_width = (4 * bb_std) / bb_mid.replace(0, np.nan)

    add_feature(
        df, "bollinger_width_20", bb_width,
        "volatility", "4 * STD_20 / SMA_20", 20
    )

    # Volume
    volume_mean = df["Volume"].rolling(
        20, min_periods=20
    ).mean()

    volume_std = df["Volume"].rolling(
        20, min_periods=20
    ).std()

    volume_z = (
        (df["Volume"] - volume_mean)
        / volume_std.replace(0, np.nan)
    )

    add_feature(
        df, "volume_zscore_20", volume_z,
        "volume", "20-session volume z-score", 20
    )

    direction = np.sign(close.diff()).fillna(0)
    obv = (direction * df["Volume"]).cumsum()

    add_feature(
        df, "obv", obv, "volume",
        "Cumulative signed volume using AdjClose direction", 1
    )

    # Calendar
    dow = df["Date"].dt.day_of_week
    month = df["Date"].dt.month

    add_feature(
        df, "day_of_week", dow, "calendar",
        "Date.dayofweek (Monday=0)", 0
    )

    add_feature(
        df, "month", month, "calendar",
        "Date.month", 0
    )

    add_feature(
        df, "turn_of_month",
        nyse_turn_of_month_flags(df["Date"]),
        "calendar", "First or last actual NYSE trading session of month", 0
    )

    # Historical return lags. No future shifts are used here.
    for lag in [1, 2, 5]:
        add_feature(
            df, f"return_lag_{lag}",
            returns.shift(lag), "lagged",
            f"log_return_1d.shift({lag})", lag + 1
        )

    # Previous session's realized return is the lagged target.
    add_feature(
        df, "target_lag_1", returns.shift(1),
        "lagged", "Previous session's realized adjusted log return", 2
    )

    # Target is kept separate from all feature columns.
    df["target"] = np.log(close.shift(-1) / close)
    df["target_date"] = df["Date"].shift(-1)

    return df


def build_feature_panel(run_dir):
    global FEATURE_REGISTRY
    FEATURE_REGISTRY = []

    prices = pd.read_parquet(run_dir / "clean_prices.parquet")
    macro = pd.read_parquet(run_dir / "macro_pit.parquet")

    prices["Date"] = pd.to_datetime(prices["Date"])
    macro["Date"] = pd.to_datetime(macro["Date"])

    required = {"Date", "Ticker", "Adj Close", "Close", "Open",
                "High", "Low", "Volume"}

    missing = required - set(prices.columns)
    if missing:
        raise ValueError(f"Missing price columns: {sorted(missing)}")

    if prices.duplicated(["Ticker", "Date"]).any():
        raise ValueError("Duplicate ticker/date price records detected")

    benchmark = prices.loc[
        prices["Ticker"] == "^GSPC", ["Date", "Adj Close"]
    ].copy()

    vix = prices.loc[
        prices["Ticker"] == "^VIX", ["Date", "Adj Close"]
    ].copy()

    benchmark = benchmark.rename(
        columns={"Adj Close": "sp500_adj_close"}
    )

    vix = vix.rename(columns={"Adj Close": "vix_level"})

    benchmark["sp500_log_return_1d"] = np.log(
        benchmark["sp500_adj_close"]
        / benchmark["sp500_adj_close"].shift(1)
    )

    vix["vix_change_1d"] = vix["vix_level"].pct_change()

    macro_keep = ["Date"] + [
        c for c in MACRO_COLUMNS if c in macro.columns
    ]

    external = (
        benchmark.merge(vix, on="Date", how="inner")
        .merge(macro[macro_keep], on="Date", how="left",
               validate="one_to_one")
    )

    stocks = prices.loc[
        ~prices["Ticker"].isin(["^GSPC", "^VIX"])
    ].copy()

    FEATURE_REGISTRY = []

    frames = []

    for ticker, group in stocks.groupby("Ticker", sort=True):
        stock = calculate_stock_features(group)

        stock = stock.merge(
            external, on="Date", how="left",
            validate="one_to_one"
        )

        # External features
        add_feature(
            stock, "vix_level", stock["vix_level"],
            "market_macro", "VIX adjusted close on same session", 0
        )

        add_feature(
            stock, "vix_change_1d", stock["vix_change_1d"],
            "market_macro", "VIX percentage change from previous session", 1
        )

        add_feature(
            stock, "treasury_spread_10y_3m",
            stock["DGS10"] - stock["DGS3MO"],
            "market_macro", "DGS10 - DGS3MO", 0
        )

        add_feature(
            stock, "sp500_log_return_1d",
            stock["sp500_log_return_1d"],
            "market_macro", "S&P 500 one-session adjusted log return", 1
        )

        for col in MACRO_COLUMNS:
            if col in stock.columns:
                add_feature(
                    stock, col, stock[col],
                    "market_macro",
                    f"Point-in-time FRED feature: {col}", 0
                )

        frames.append(stock)

    panel = pd.concat(frames, ignore_index=True)
    panel = panel.sort_values(
        ["Ticker", "Date"]
    ).reset_index(drop=True)

    # Build one canonical registry entry per feature.
    registry = pd.DataFrame(FEATURE_REGISTRY)

    if registry.empty:
        raise ValueError("Feature registry is empty")

    metadata_columns = ["family", "formula", "lookback"]
    consistency = registry.groupby("name")[metadata_columns].nunique(
        dropna=False
    )

    conflicts = consistency[(consistency > 1).any(axis=1)]

    if not conflicts.empty:
        raise ValueError(
            "Conflicting feature definitions detected: "
            + ", ".join(conflicts.index.tolist())
        )

    # Preserve original feature order while removing per-ticker duplicates.
    registry = registry.drop_duplicates(
        subset=["name"],
        keep="first",
    ).reset_index(drop=True)

    feature_columns = registry["name"].tolist()

    if "target" in feature_columns or "target_date" in feature_columns:
        raise AssertionError("Target leaked into feature registry")

    if any("shift(-" in formula for formula in registry["formula"]):
        raise AssertionError("Future shift found in feature registry")

    # Remove the initial indicator warm-up period.
    panel = panel.loc[
        panel["sma_200"].notna()
        & panel["target"].notna()
    ].copy()

    return panel, feature_columns, registry


def chronological_split(panel, train_ratio=0.70, val_ratio=0.15):
    dates = np.array(sorted(panel["Date"].unique()))

    n = len(dates)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    if train_end == 0 or val_end >= n:
        raise ValueError("Insufficient dates for chronological splitting")

    val_start = pd.Timestamp(dates[train_end])
    test_start = pd.Timestamp(dates[val_end])

    train = panel[panel["Date"] < val_start].copy()
    val = panel[
        (panel["Date"] >= val_start) &
        (panel["Date"] < test_start)
    ].copy()
    test = panel[panel["Date"] >= test_start].copy()

    # Remove labels whose next-session outcome crosses a split boundary.
    train = train[train["target_date"] < val_start].copy()
    val = val[val["target_date"] < test_start].copy()

    # The final test row has no observed next-session target.
    test = test[test["target_date"].notna()].copy()

    if train.empty or val.empty or test.empty:
        raise ValueError("A chronological split is empty after purging")

    assert train["target_date"].max() < val["Date"].min()
    assert val["target_date"].max() < test["Date"].min()

    return train, val, test


def make_sequences(df, feature_columns, sequence_length):
    X, y, metadata = [], [], []

    for ticker, group in df.groupby("Ticker", sort=True):
        group = group.sort_values("Date").reset_index(drop=True)

        features = group[feature_columns].to_numpy(dtype=np.float32)
        targets = group["target"].to_numpy(dtype=np.float32)

        for end in range(sequence_length - 1, len(group)):
            start = end - sequence_length + 1

            X.append(features[start:end + 1])
            y.append(targets[end])

            metadata.append({
                "Ticker": ticker,
                "Date": group.loc[end, "Date"],
                "TargetDate": group.loc[end, "target_date"],
            })

    if not X:
        raise ValueError("No sequences generated")

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=np.float32),
        pd.DataFrame(metadata),
    )


def run_pipeline(run_id):
    run_dir = Path("data/processed") / run_id
    output_dir = run_dir / "features"
    output_dir.mkdir(parents=True, exist_ok=True)

    with open("config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    target_config = config["target"]
    if target_config["name"] != "next_day_adjusted_log_return":
        raise ValueError("Unexpected target configuration")

    panel, feature_columns, registry = build_feature_panel(run_dir)

    # Preserve engineered panel before preprocessing.
    panel.to_parquet(
        output_dir / "feature_panel.parquet", index=False
    )

    registry.to_csv(
        output_dir / "feature_registry.csv", index=False
    )

    train, val, test = chronological_split(
        panel,
        train_ratio=config["experiment"]["train_ratio"],
        val_ratio=config["experiment"]["validation_ratio"],
    )

    # Fit imputer and feature scaler on training rows only.
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    train_values = imputer.fit_transform(train[feature_columns])
    scaler.fit(train_values)

    def transform(frame):
        result = frame.copy()
        values = imputer.transform(result[feature_columns])

        scaled_features = pd.DataFrame(
            scaler.transform(values),
            index=result.index,
            columns=feature_columns,
            dtype="float64",
        )

        result = result.drop(columns=feature_columns)
        result = pd.concat([result, scaled_features], axis=1)

        return result

    train_scaled = transform(train)
    val_scaled = transform(val)
    test_scaled = transform(test)

    # Separate target scaler, fitted on training targets only.
    target_scaler = StandardScaler()
    train_scaled["target_scaled"] = target_scaler.fit_transform(
        train[["target"]]
    ).ravel()

    val_scaled["target_scaled"] = target_scaler.transform(
        val[["target"]]
    ).ravel()

    test_scaled["target_scaled"] = target_scaler.transform(
        test[["target"]]
    ).ravel()

    # Sequence generation is performed independently per split.
    sequence_length = int(config["experiment"]["sequence_length"])

    for name, frame in [
        ("train", train_scaled),
        ("validation", val_scaled),
        ("test", test_scaled),
    ]:
        frame_for_sequences = frame.copy()
        frame_for_sequences["target"] = frame_for_sequences["target_scaled"]

        X, y, metadata = make_sequences(
            frame_for_sequences,
            feature_columns,
            sequence_length,
        )

        np.savez_compressed(
            output_dir / f"{name}_sequences.npz",
            X=X,
            y=y,
        )

        metadata.to_csv(
            output_dir / f"{name}_sequence_metadata.csv",
            index=False,
        )

        print(
            f"{name.upper()}: sequences={len(X)}, "
            f"X_shape={X.shape}, y_shape={y.shape}"
        )

    joblib.dump(
        imputer, output_dir / "feature_imputer.joblib"
    )
    joblib.dump(
        scaler, output_dir / "feature_scaler.joblib"
    )
    joblib.dump(
        target_scaler, output_dir / "target_scaler.joblib"
    )

    with open(output_dir / "feature_columns.json", "w",
              encoding="utf-8") as f:
        json.dump(feature_columns, f, indent=2)

    summary = {
        "run_id": run_id,
        "target": target_config,
        "feature_count": len(feature_columns),
        "features": feature_columns,
        "sequence_length": sequence_length,
        "split_dates": {
            "train_end": str(train["Date"].max()),
            "validation_start": str(val["Date"].min()),
            "validation_end": str(val["Date"].max()),
            "test_start": str(test["Date"].min()),
            "test_end": str(test["Date"].max()),
        },
        "scalers_fit_on": "training rows only",
        "sequence_windows_cross_split_boundaries": False,
    }

    with open(output_dir / "feature_build_summary.json", "w",
              encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    print("\nFEATURE PIPELINE COMPLETE")
    print("Output:", output_dir)
    print("Features:", len(feature_columns))
    print("Rows:", len(panel))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    run_pipeline(args.run_id)
