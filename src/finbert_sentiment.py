from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sentiment import map_timestamp_to_session, add_sentiment_features

RUN_DIR = ROOT / "data" / "processed" / "20261205T145030Z"
FEATURE_DIR = RUN_DIR / "features"
OUTPUT_DIR = RUN_DIR / "sentiment"
REPORT_DIR = ROOT / "reports" / "sentiment"

NEWS_PATH = RUN_DIR / "clean_news.parquet"
FINBERT_PATH = OUTPUT_DIR / "finbert_scored_news.csv"
PANEL_PATH = FEATURE_DIR / "feature_panel.parquet"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def main():

    print("\n========== FINBERT SENTIMENT PIPELINE ==========")

    # --------------------------------------------------------
    # Load original news, FinBERT predictions and price panel.
    # --------------------------------------------------------

    original_news = pd.read_parquet(NEWS_PATH)
    news = pd.read_csv(FINBERT_PATH)
    panel = pd.read_parquet(PANEL_PATH)

    required_news = {
        "id",
        "published_at_utc",
        "ticker",
        "news_scope",
        "finbert_score",
        "finbert_label",
        "finbert_confidence",
        "finbert_positive",
        "finbert_negative",
        "finbert_neutral",
    }

    missing = required_news.difference(news.columns)

    if missing:
        raise ValueError(
            f"Missing FinBERT columns: {sorted(missing)}"
        )

    # --------------------------------------------------------
    # Validate that predictions correspond to original news.
    # --------------------------------------------------------

    original_news = original_news.drop_duplicates(
        subset=["headline", "ticker"],
        keep="first",
    ).copy()

    original_ids = set(
        original_news["id"].astype(str)
    )

    scored_ids = set(
        news["id"].astype(str)
    )

    if news["id"].duplicated().any():
        raise ValueError("Duplicate IDs found in FinBERT output.")

    if original_ids != scored_ids:
        raise ValueError(
            "FinBERT article IDs do not match the original "
            "deduplicated news dataset."
        )

    if len(news) != len(original_news):
        raise ValueError(
            "FinBERT and original news row counts do not match."
        )

    news["id"] = news["id"].astype(str)
    news["finbert_score"] = pd.to_numeric(
        news["finbert_score"],
        errors="raise",
    )

    news["finbert_label"] = (
        news["finbert_label"]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    allowed_labels = {"positive", "negative", "neutral"}

    unexpected_labels = (
        set(news["finbert_label"].dropna().unique())
        - allowed_labels
    )

    if unexpected_labels:
        raise ValueError(
            f"Unexpected FinBERT labels: {unexpected_labels}"
        )

    if not news["finbert_score"].between(-1, 1).all():
        raise ValueError("FinBERT scores must be between -1 and 1.")

    # --------------------------------------------------------
    # Obtain actual trading sessions from the price panel.
    # --------------------------------------------------------

    sessions = pd.DatetimeIndex(
        pd.to_datetime(panel["Date"])
        .dt.normalize()
        .unique()
    ).sort_values()

    print("Original deduplicated news:", len(original_news))
    print("FinBERT scored articles:", len(news))
    print("Price-panel rows:", len(panel))
    print("Trading sessions:", len(sessions))

    # --------------------------------------------------------
    # Map publication timestamps to trading sessions.
    # --------------------------------------------------------

    print("\nMAPPING NEWS TO TRADING SESSIONS...")

    news["session_date"] = news[
        "published_at_utc"
    ].apply(
        lambda value: map_timestamp_to_session(
            value,
            sessions,
        )
    )

    mapped = news.dropna(
        subset=["session_date"]
    ).copy()

    unmapped_count = len(news) - len(mapped)

    print("Mapped articles:", len(mapped))
    print("Unmapped articles:", unmapped_count)

    # --------------------------------------------------------
    # Company-level FinBERT sentiment.
    # --------------------------------------------------------

    print("\nAGGREGATING COMPANY SENTIMENT...")

    company_news = mapped.dropna(
        subset=["ticker"]
    ).copy()

    daily = (
        company_news.groupby(
            ["session_date", "ticker"]
        )
        .agg(
            daily_sentiment=(
                "finbert_score",
                "mean",
            ),
            news_count=(
                "finbert_score",
                "size",
            ),
            positive_share=(
                "finbert_label",
                lambda values: (
                    values == "positive"
                ).mean(),
            ),
            negative_share=(
                "finbert_label",
                lambda values: (
                    values == "negative"
                ).mean(),
            ),
        )
        .reset_index()
    )

    # --------------------------------------------------------
    # Market-wide FinBERT sentiment.
    # Only market-scoped news contributes.
    # --------------------------------------------------------

    print("\nAGGREGATING MARKET SENTIMENT...")

    market_news = mapped.loc[
        mapped["news_scope"].eq("market")
    ].copy()

    market = (
        market_news.groupby("session_date")
        .agg(
            market_sentiment=(
                "finbert_score",
                "mean",
            ),
            market_news_count=(
                "finbert_score",
                "size",
            ),
            market_positive_share=(
                "finbert_label",
                lambda values: (
                    values == "positive"
                ).mean(),
            ),
            market_negative_share=(
                "finbert_label",
                lambda values: (
                    values == "negative"
                ).mean(),
            ),
        )
        .reset_index()
        .sort_values("session_date")
    )

    # Explicit heuristic: mean FinBERT scores within +/- 0.05
    # are treated as neutral market sentiment.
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

    # --------------------------------------------------------
    # Build the same sentiment features as the VADER pipeline.
    # --------------------------------------------------------

    print("\nBUILDING FINBERT FEATURE PANEL...")

    enhanced = add_sentiment_features(
        panel,
        daily,
    )

    print("Enhanced panel shape:", enhanced.shape)

    # --------------------------------------------------------
    # Save separate FinBERT outputs.
    # --------------------------------------------------------

    news.to_parquet(
        OUTPUT_DIR / "scored_news_finbert.parquet",
        index=False,
    )

    mapped.to_parquet(
        OUTPUT_DIR / "mapped_news_finbert.parquet",
        index=False,
    )

    daily.to_parquet(
        OUTPUT_DIR / "daily_ticker_sentiment_finbert.parquet",
        index=False,
    )

    market.to_csv(
        REPORT_DIR / "market_mood_series_finbert.csv",
        index=False,
    )

    enhanced.to_parquet(
        OUTPUT_DIR / "feature_panel_with_finbert.parquet",
        index=False,
    )

    # --------------------------------------------------------
    # Save implementation summary.
    # --------------------------------------------------------

    summary = {
        "sentiment_model": "ProsusAI/finbert",
        "inference_location": "Google Colab GPU",
        "inference_rerun_required": False,
        "original_deduplicated_news_rows": int(len(original_news)),
        "finbert_scored_news_rows": int(len(news)),
        "mapped_news_rows": int(len(mapped)),
        "unmapped_news_rows": int(unmapped_count),
        "ticker_daily_rows": int(len(daily)),
        "market_mood_sessions": int(len(market)),
        "unique_tickers": sorted(
            daily["ticker"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        ),
        "sentiment_score_definition": (
            "finbert_positive - finbert_negative"
        ),
        "positive_share_definition": (
            "Fraction of articles classified as positive by FinBERT."
        ),
        "negative_share_definition": (
            "Fraction of articles classified as negative by FinBERT."
        ),
        "market_mood_rule": (
            "Mean market FinBERT score >= 0.05 is bullish; "
            "<= -0.05 is bearish; otherwise neutral."
        ),
        "timestamp_rule": (
            "News before 16:00 ET on a trading day maps to that "
            "session. News at or after 16:00 ET maps to the next "
            "available session. Weekends and holidays map to "
            "the next available trading session."
        ),
        "features": [
            "daily_sentiment",
            "sentiment_momentum_3d",
            "news_volume_spike",
            "news_count",
            "positive_share",
            "negative_share",
        ],
        "outputs": [
            "scored_news_finbert.parquet",
            "mapped_news_finbert.parquet",
            "daily_ticker_sentiment_finbert.parquet",
            "market_mood_series_finbert.csv",
            "feature_panel_with_finbert.parquet",
        ],
    }

    with open(
        REPORT_DIR / "phase8_finbert_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=4,
        )

    print("\nFINBERT PIPELINE COMPLETED.")
    print("Daily ticker rows:", len(daily))
    print("Market mood sessions:", len(market))
    print("Saved outputs to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
