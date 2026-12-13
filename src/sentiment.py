from pathlib import Path
import re
import json

import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

RUN_DIR = ROOT / "data" / "processed" / "20261205T145030Z"
FEATURE_DIR = RUN_DIR / "features"
NEWS_PATH = RUN_DIR / "clean_news.parquet"

OUTPUT_DIR = RUN_DIR / "sentiment"
REPORT_DIR = ROOT / "reports" / "sentiment"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TIMEZONE = "America/New_York"
CLOSE_HOUR = 16

analyzer = SentimentIntensityAnalyzer()


# ============================================================
# 2. TEXT CLEANING
# ============================================================

def clean_text(text, ticker=None):
    """Clean financial news text."""

    if pd.isna(text):
        return ""

    text = str(text).lower()

    # Remove URLs.
    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text,
    )

    # Remove HTML.
    text = re.sub(
        r"<[^>]+>",
        " ",
        text,
    )

    # Remove cashtags.
    text = re.sub(
        r"\$[a-z]{1,6}\b",
        " ",
        text,
    )

    # Remove ticker when it is available.
    if ticker is not None and not pd.isna(ticker):

        ticker_text = str(ticker).strip().lower()

        if ticker_text:
            text = re.sub(
                rf"\b{re.escape(ticker_text)}\b",
                " ",
                text,
            )

    # Remove common financial-news boilerplate.
    boilerplate = [
        "click here",
        "read more",
        "disclaimer",
        "all rights reserved",
        "market data delayed",
        "subscribe now",
    ]

    for phrase in boilerplate:
        text = text.replace(phrase, " ")

    # Remove unnecessary characters.
    text = re.sub(
        r"[^a-z0-9\s.,!?'-]",
        " ",
        text,
    )

    # Normalize whitespace.
    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text.strip()


# ============================================================
# 3. TIMESTAMP-TO-TRADING-SESSION MAPPING
# ============================================================

def map_timestamp_to_session(timestamp, sessions):
    """
    Map UTC news publication time to an available trading session.

    Before 16:00 ET on a trading day:
        Same trading session.

    At or after 16:00 ET:
        Next available trading session.

    Weekend or holiday:
        Next available trading session.

    Dates beyond the available price calendar:
        NaT.
    """

    timestamp = pd.Timestamp(timestamp)

    # Convert publication timestamp to UTC.
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize("UTC")
    else:
        timestamp = timestamp.tz_convert("UTC")

    # Convert UTC to New York local time.
    local_time = timestamp.tz_convert(TIMEZONE)

    local_date = pd.Timestamp(local_time.date())

    # Use actual price-panel trading sessions.
    sessions = pd.DatetimeIndex(
        pd.to_datetime(sessions)
    ).normalize()

    sessions = sessions.sort_values().unique()

    # Determine whether publication date is a trading session.
    is_trading_day = local_date in sessions

    # Before market close on a trading day.
    if is_trading_day and local_time.hour < CLOSE_HOUR:
        candidate = local_date

    # After market close, weekend or holiday.
    else:
        candidate = local_date + pd.Timedelta(days=1)

    # Find the next available trading session.
    position = sessions.searchsorted(
        candidate,
        side="left",
    )

    if position >= len(sessions):
        return pd.NaT

    return sessions[position]


# ============================================================
# 4. VADER NEWS SCORING
# ============================================================

def score_news(news):
    """Clean headlines and summaries and calculate VADER scores."""

    news = news.copy()

    news["ticker"] = news["ticker"].astype("string")

    news["clean_headline"] = news.apply(
        lambda row: clean_text(
            row["headline"],
            row["ticker"],
        ),
        axis=1,
    )

    news["clean_summary"] = news["summary"].fillna("").apply(
        clean_text
    )

    news["clean_text"] = (
        news["clean_headline"]
        + " "
        + news["clean_summary"]
    ).str.strip()

    # VADER sentiment scores.
    scores = news["clean_text"].apply(
        analyzer.polarity_scores
    )

    news["vader_compound"] = scores.apply(
        lambda value: value["compound"]
    )

    news["vader_positive"] = scores.apply(
        lambda value: value["pos"]
    )

    news["vader_neutral"] = scores.apply(
        lambda value: value["neu"]
    )

    news["vader_negative"] = scores.apply(
        lambda value: value["neg"]
    )

    # FinBERT is not executed because its model weights
    # and required libraries are unavailable locally.
    news["finbert_status"] = (
        "not_run_model_unavailable"
    )

    return news


# ============================================================
# 5. DAILY SENTIMENT AGGREGATION
# ============================================================

def aggregate_sentiment(news, sessions):
    """Aggregate news into ticker sentiment and market mood."""

    news = news.copy()

    news["session_date"] = news[
        "published_at_utc"
    ].apply(
        lambda value: map_timestamp_to_session(
            value,
            sessions,
        )
    )

    # Exclude news without an available trading session.
    mapped = news.dropna(
        subset=["session_date"]
    ).copy()

    # --------------------------------------------------------
    # Company-level sentiment.
    # --------------------------------------------------------

    company_news = mapped.dropna(
        subset=["ticker"]
    ).copy()

    daily = (
        company_news.groupby(
            ["session_date", "ticker"]
        )
        .agg(
            daily_sentiment=(
                "vader_compound",
                "mean",
            ),
            news_count=(
                "vader_compound",
                "size",
            ),
            positive_share=(
                "vader_compound",
                lambda values: (
                    values >= 0.05
                ).mean(),
            ),
            negative_share=(
                "vader_compound",
                lambda values: (
                    values <= -0.05
                ).mean(),
            ),
        )
        .reset_index()
    )

    # --------------------------------------------------------
    # Market-wide sentiment.
    # --------------------------------------------------------

    # Only genuinely market-wide news contributes to market mood.
    market_news = mapped.loc[
        mapped["news_scope"].eq("market")
    ].copy()

    market = (
        market_news.groupby("session_date")
        .agg(
            market_sentiment=(
                "vader_compound",
                "mean",
            ),
            market_news_count=(
                "vader_compound",
                "size",
            ),
        )
        .reset_index()
        .sort_values("session_date")
    )

    # Classify market mood.
    market["market_mood"] = np.select(
        [
            market["market_sentiment"] >= 0.05,
            market["market_sentiment"] <= -0.05,
        ],
        [
            "bullish",
            "bearish",
        ],
        default="neutral",
    )

    return daily, market, mapped


# ============================================================
# 6. SENTIMENT FEATURE ENGINEERING
# ============================================================

def add_sentiment_features(panel, daily):
    """Join sentiment data to the original price feature panel."""

    panel = panel.copy()

    panel["Date"] = pd.to_datetime(
        panel["Date"]
    ).dt.normalize()

    daily = daily.rename(
        columns={
            "session_date": "Date",
            "ticker": "Ticker"
        }
    )

    # Join without changing the original feature panel.
    result = panel.merge(
        daily,
        on=["Date", "Ticker"],
        how="left",
        validate="one_to_one",
    )

    result = result.sort_values(
        ["Ticker", "Date"]
    ).reset_index(drop=True)

    # Missing news means no observed news sentiment.
    result["daily_sentiment"] = (
        result["daily_sentiment"].fillna(0.0)
    )

    result["news_count"] = (
        result["news_count"]
        .fillna(0)
        .astype(int)
    )

    result["positive_share"] = (
        result["positive_share"].fillna(0.0)
    )

    result["negative_share"] = (
        result["negative_share"].fillna(0.0)
    )

    grouped = result.groupby(
        "Ticker",
        sort=False,
    )

    # --------------------------------------------------------
    # Three-session sentiment momentum.
    # --------------------------------------------------------

    result["sentiment_momentum_3d"] = (
        grouped["daily_sentiment"].transform(
            lambda values: (
                values - values.shift(3)
            )
        )
    )

    # --------------------------------------------------------
    # News volume spike.
    #
    # Today's volume is compared with the previous 20 sessions.
    # Current-day volume is excluded from the baseline.
    # --------------------------------------------------------

    prior_mean = grouped["news_count"].transform(
        lambda values: (
            values.shift(1)
            .rolling(
                window=20,
                min_periods=5,
            )
            .mean()
        )
    )

    prior_std = grouped["news_count"].transform(
        lambda values: (
            values.shift(1)
            .rolling(
                window=20,
                min_periods=5,
            )
            .std()
        )
    )

    result["news_volume_spike"] = (
        result["news_count"]
        > (
            prior_mean
            + 2 * prior_std
        )
    ).astype(int)

    result["sentiment_momentum_3d"] = (
        result["sentiment_momentum_3d"].fillna(0.0)
    )

    return result


# ============================================================
# 7. MAIN PIPELINE
# ============================================================

def main():

    print("\n========== PHASE 8: SENTIMENT ANALYSIS ==========")

    # Load news.
    news = pd.read_parquet(
        NEWS_PATH
    )

    # Load original price feature panel.
    panel = pd.read_parquet(
        FEATURE_DIR / "feature_panel.parquet"
    )

    # Obtain actual available trading sessions.
    sessions = pd.DatetimeIndex(
        pd.to_datetime(
            panel["Date"]
        ).dt.normalize().unique()
    ).sort_values()

    print("\nDATASET")
    print("Original news rows:", len(news))
    print("Price-panel rows:", len(panel))
    print("Trading sessions:", len(sessions))

    # --------------------------------------------------------
    # Remove duplicate headline/ticker combinations.
    # This preserves the same headline associated with
    # different company tickers.
    # --------------------------------------------------------

    before_deduplication = len(news)

    news = news.drop_duplicates(
        subset=["headline", "ticker"],
        keep="first",
    ).copy()

    print(
        "Duplicates removed:",
        before_deduplication - len(news),
    )

    print(
        "News after deduplication:",
        len(news),
    )

    # --------------------------------------------------------
    # Score news.
    # --------------------------------------------------------

    print("\nSCORING NEWS WITH VADER...")

    scored = score_news(news)

    print("VADER scoring completed.")

    # --------------------------------------------------------
    # Map timestamps and aggregate.
    # --------------------------------------------------------

    print("\nMAPPING NEWS TO TRADING SESSIONS...")

    daily, market, mapped = aggregate_sentiment(
        scored,
        sessions,
    )

    unmapped_count = len(scored) - len(mapped)

    print("\nMAPPING RESULTS")
    print("Mapped news rows:", len(mapped))
    print("Unmapped news rows:", unmapped_count)
    print("Ticker sentiment rows:", len(daily))
    print("Market mood sessions:", len(market))

    # --------------------------------------------------------
    # Create enhanced feature panel.
    # --------------------------------------------------------

    print("\nBUILDING SENTIMENT FEATURES...")

    enhanced = add_sentiment_features(
        panel,
        daily,
    )

    print(
        "Enhanced feature panel:",
        enhanced.shape,
    )

    # --------------------------------------------------------
    # Save outputs.
    # --------------------------------------------------------

    scored.to_parquet(
        OUTPUT_DIR / "scored_news_vader.parquet",
        index=False,
    )

    mapped.to_parquet(
        OUTPUT_DIR / "mapped_news_vader.parquet",
        index=False,
    )

    daily.to_parquet(
        OUTPUT_DIR / "daily_ticker_sentiment.parquet",
        index=False,
    )

    market.to_csv(
        REPORT_DIR / "market_mood_series.csv",
        index=False,
    )

    enhanced.to_parquet(
        OUTPUT_DIR / "feature_panel_with_sentiment.parquet",
        index=False,
    )

    # --------------------------------------------------------
    # Save implementation summary.
    # --------------------------------------------------------

    summary = {
        "news_rows_after_deduplication": int(
            len(news)
        ),
        "mapped_news_rows": int(
            len(mapped)
        ),
        "unmapped_news_rows": int(
            unmapped_count
        ),
        "ticker_daily_rows": int(
            len(daily)
        ),
        "market_mood_sessions": int(
            len(market)
        ),
        "tickers": sorted(
            daily["ticker"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        ),
        "sentiment_model": "VADER",
        "finbert_status": (
            "Not run: model weights and libraries unavailable"
        ),
        "features": [
            "daily_sentiment",
            "sentiment_momentum_3d",
            "news_volume_spike",
            "news_count",
            "positive_share",
            "negative_share",
        ],
        "timestamp_rule": (
            "News published before 16:00 ET on a trading "
            "day maps to that session. News at or after "
            "16:00 ET maps to the next available session. "
            "Weekends and holidays map to the next "
            "available trading session."
        ),
    }

    with open(
        REPORT_DIR / "phase8_sentiment_summary.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=2,
        )

    # --------------------------------------------------------
    # Print market mood distribution.
    # --------------------------------------------------------

    print("\n========== MARKET MOOD DISTRIBUTION ==========")

    print(
        market["market_mood"]
        .value_counts()
        .to_string()
    )

    print("\n========== SENTIMENT FEATURE SUMMARY ==========")

    print(
        enhanced[
            [
                "daily_sentiment",
                "sentiment_momentum_3d",
                "news_count",
                "news_volume_spike",
            ]
        ].describe().to_string()
    )

    print("\n========== SAVED OUTPUTS ==========")

    print("Sentiment data:", OUTPUT_DIR)
    print("Sentiment reports:", REPORT_DIR)

    print("\nPHASE 8 SENTIMENT ENGINE COMPLETED")


# ============================================================
# 8. SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()