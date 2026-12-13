"""
Stock AI System - Phase 2
Data cleaning, exchange-calendar alignment, anomaly detection,
quarantine, validation, and data-quality reporting.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import pandera.pandas as pa


# ---------------------------------------------------------
# 1. PROJECT CONFIGURATION
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

RAW_ROOT = ROOT / "data" / "raw"
PROCESSED_ROOT = ROOT / "data" / "processed"
QUARANTINE_ROOT = ROOT / "data" / "quarantine"
REPORT_ROOT = ROOT / "reports"

PRICE_KEY = ["Date", "Ticker"]

PRICE_COLUMNS = [
    "Date",
    "Open",
    "High",
    "Low",
    "Close",
    "Adj Close",
    "Volume",
    "Dividends",
    "Stock Splits",
    "Ticker",
    "Source",
]

MACRO_COLUMNS = [
    "Date",
    "DGS10",
    "DGS3MO",
    "CPIAUCSL",
    "UNRATE",
    "Source",
]

NEWS_KEY = ["id"]

MAX_SHORT_GAP = 3
MACRO_FFILL_LIMIT = 3

ROLLING_WINDOW = 60
ROLLING_MIN_PERIODS = 20

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logger = logging.getLogger("stock_ai.clean")


# ---------------------------------------------------------
# 2. LOAD RAW DATA
# ---------------------------------------------------------

def load_latest_raw_run():

    manifests = list(RAW_ROOT.glob("*/manifest.json"))

    if not manifests:
        raise FileNotFoundError(
            "No successful raw ingestion manifest found."
        )

    manifests.sort(
        key=lambda p: json.loads(
            p.read_text(encoding="utf-8")
        ).get("created_at_utc", "")
    )

    manifest_path = manifests[-1]

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    if manifest.get("status") != "success":
        raise RuntimeError(
            "Latest raw ingestion run was not successful."
        )

    run_dir = manifest_path.parent

    prices = pd.read_parquet(
        run_dir / "prices" / "prices.parquet"
    )

    macro = pd.read_parquet(
        run_dir / "macro" / "fred.parquet"
    )

    news = pd.read_parquet(
        run_dir / "news" / "news.parquet"
    )

    return manifest, run_dir, prices, macro, news


# ---------------------------------------------------------
# 3. DUPLICATE HANDLING
# ---------------------------------------------------------

def remove_duplicate_prices(prices):

    before = len(prices)

    prices = (
        prices.sort_values(["Date", "Ticker"])
        .drop_duplicates(
            subset=PRICE_KEY,
            keep="last",
        )
    )

    removed = before - len(prices)

    return prices.reset_index(drop=True), removed


def remove_duplicate_news(news):

    before = len(news)

    news = news.drop_duplicates(
        subset=NEWS_KEY,
        keep="last",
    )

    return news.reset_index(drop=True), before - len(news)


# ---------------------------------------------------------
# 4. OHLC VALIDATION
# ---------------------------------------------------------

def find_invalid_ohlc(prices):

    numeric = [
        "Open",
        "High",
        "Low",
        "Close",
    ]

    invalid_numeric = ~np.isfinite(
        prices[numeric].to_numpy(dtype=float)
    ).all(axis=1)

    invalid = (
        (prices["High"] < prices["Low"])
        | (prices["High"] < prices["Open"])
        | (prices["High"] < prices["Close"])
        | (prices["Low"] > prices["Open"])
        | (prices["Low"] > prices["Close"])
        | (prices[numeric] <= 0).any(axis=1)
        | invalid_numeric
    )

    return invalid.fillna(True)


# ---------------------------------------------------------
# 5. EXCHANGE CALENDAR
# ---------------------------------------------------------

def get_exchange_sessions(start_date, end_date):

    calendar = mcal.get_calendar("NYSE")

    schedule = calendar.schedule(
        start_date=pd.Timestamp(start_date),
        end_date=pd.Timestamp(end_date),
    )

    sessions = schedule.index

    if sessions.tz is not None:
        sessions = sessions.tz_localize(None)

    return sessions.normalize()


# ---------------------------------------------------------
# 6. GAP DETECTION
# ---------------------------------------------------------

def get_missing_gap_groups(missing_dates, sessions):

    if len(missing_dates) == 0:
        return []

    sessions = pd.DatetimeIndex(
        sessions
    ).normalize()

    dates = pd.DatetimeIndex(
        missing_dates
    ).normalize().sort_values()

    positions = sessions.get_indexer(dates)

    if (positions < 0).any():
        raise ValueError(
            "Missing dates contain values outside "
            "the exchange calendar."
        )

    groups = []

    current = [dates[0]]

    previous_position = positions[0]

    for date, position in zip(
        dates[1:],
        positions[1:],
    ):

        if position == previous_position + 1:

            current.append(date)

        else:

            groups.append(
                pd.DatetimeIndex(current)
            )

            current = [date]

        previous_position = position

    groups.append(
        pd.DatetimeIndex(current)
    )

    return groups


# ---------------------------------------------------------
# 7. PRICE CALENDAR ALIGNMENT
# ---------------------------------------------------------

def align_prices_to_calendar(prices, sessions):

    aligned_parts = []

    calendar_exceptions = []

    unresolved_gaps = []

    gaps_filled = 0

    sessions = pd.DatetimeIndex(
        sessions
    ).normalize()

    original_dates = pd.DatetimeIndex(
        prices["Date"].unique()
    )

    invalid_calendar_dates = original_dates.difference(
        sessions
    )

    # -----------------------------------------------
    # Quarantine observations outside NYSE sessions
    # -----------------------------------------------

    if len(invalid_calendar_dates):

        exception_rows = prices[
            prices["Date"].isin(invalid_calendar_dates)
        ].copy()

        exception_rows["quarantine_reason"] = (
            "Date is not an NYSE trading session"
        )

        calendar_exceptions.append(
            exception_rows
        )

        prices = prices[
            prices["Date"].isin(sessions)
        ].copy()

    tickers = sorted(
        prices["Ticker"].unique()
    )

    # -----------------------------------------------
    # Align each instrument independently
    # -----------------------------------------------

    for ticker in tickers:

        group = prices[
            prices["Ticker"] == ticker
        ].copy()

        group = group.sort_values("Date")

        group = group.set_index("Date")

        # Original observations are not synthetic.
        group["is_synthetic"] = False

        # Reindex to the complete NYSE calendar.
        group = group.reindex(sessions)

        missing_mask = group["Close"].isna()

        missing_dates = group.index[
            missing_mask
        ]

        gap_groups = get_missing_gap_groups(
            missing_dates,
            group.index,
        )

        # -------------------------------------------
        # Process each missing-date group
        # -------------------------------------------

        for gap in gap_groups:

            previous_positions = np.where(
                (group.index < gap[0])
                & group["Close"].notna()
            )[0]

            previous_exists = (
                len(previous_positions) > 0
            )

            if (
                len(gap) <= MAX_SHORT_GAP
                and previous_exists
            ):

                previous_date = group.index[
                    previous_positions[-1]
                ]

                previous = group.loc[
                    previous_date
                ]

                previous_close = previous["Close"]

                if pd.isna(previous_close):
                    continue

                for date in gap:

                    group.loc[date, "Open"] = previous_close
                    group.loc[date, "High"] = previous_close
                    group.loc[date, "Low"] = previous_close
                    group.loc[date, "Close"] = previous_close

                    group.loc[date, "Adj Close"] = (
                        previous["Adj Close"]
                        if pd.notna(previous["Adj Close"])
                        else previous_close
                    )

                    group.loc[date, "Volume"] = 0
                    group.loc[date, "Dividends"] = 0
                    group.loc[date, "Stock Splits"] = 0

                    group.loc[date, "Source"] = (
                        "synthetic_forward_fill"
                    )

                    group.loc[date, "is_synthetic"] = True

                    gaps_filled += 1

            else:

                gap_rows = pd.DataFrame({
                    "Date": gap,
                    "Ticker": ticker,
                    "quarantine_reason": (
                        "Unresolved price gap exceeding "
                        "three sessions or lacking prior price"
                    ),
                })

                unresolved_gaps.append(
                    gap_rows
                )

        group["Ticker"] = ticker

        group.index.name = "Date"

        aligned_parts.append(
            group.reset_index()
        )

    # -----------------------------------------------
    # Combine aligned instruments
    # -----------------------------------------------

    if aligned_parts:

        aligned = pd.concat(
            aligned_parts,
            ignore_index=True,
        )

    else:

        aligned = pd.DataFrame(
            columns=[
                *PRICE_COLUMNS,
                "is_synthetic",
            ]
        )

    aligned = aligned.sort_values(
        ["Ticker", "Date"]
    ).reset_index(drop=True)

    calendar_exception_df = (
        pd.concat(
            calendar_exceptions,
            ignore_index=True,
        )
        if calendar_exceptions
        else pd.DataFrame()
    )

    unresolved_gap_df = (
        pd.concat(
            unresolved_gaps,
            ignore_index=True,
        )
        if unresolved_gaps
        else pd.DataFrame()
    )

    return (
        aligned,
        calendar_exception_df,
        unresolved_gap_df,
        gaps_filled,
    )


# ---------------------------------------------------------
# 8. POINT-IN-TIME OUTLIER DETECTION
# ---------------------------------------------------------

def flag_price_outliers(prices):

    prices = prices.sort_values(
        ["Ticker", "Date"]
    ).copy()

    prices["daily_return"] = (
        prices.groupby("Ticker")["Close"]
        .pct_change(fill_method=None)
    )

    # -----------------------------------------------
    # Historical rolling z-score
    # Previous observations only
    # -----------------------------------------------

    prices["rolling_mean"] = (
        prices.groupby("Ticker")["daily_return"]
        .transform(
            lambda s: s.shift(1).rolling(
                ROLLING_WINDOW,
                min_periods=ROLLING_MIN_PERIODS,
            ).mean()
        )
    )

    prices["rolling_std"] = (
        prices.groupby("Ticker")["daily_return"]
        .transform(
            lambda s: s.shift(1).rolling(
                ROLLING_WINDOW,
                min_periods=ROLLING_MIN_PERIODS,
            ).std()
        )
    )

    prices["rolling_zscore"] = (
        (
            prices["daily_return"]
            - prices["rolling_mean"]
        )
        / prices["rolling_std"].replace(
            0,
            np.nan,
        )
    )

    prices["outlier_rolling_z"] = (
        prices["rolling_zscore"].abs() > 3
    ).fillna(False)

    # -----------------------------------------------
    # Historical rolling IQR
    # Previous observations only
    # -----------------------------------------------

    prices["iqr_q1"] = (
        prices.groupby("Ticker")["daily_return"]
        .transform(
            lambda s: s.shift(1).rolling(
                ROLLING_WINDOW,
                min_periods=ROLLING_MIN_PERIODS,
            ).quantile(0.25)
        )
    )

    prices["iqr_q3"] = (
        prices.groupby("Ticker")["daily_return"]
        .transform(
            lambda s: s.shift(1).rolling(
                ROLLING_WINDOW,
                min_periods=ROLLING_MIN_PERIODS,
            ).quantile(0.75)
        )
    )

    iqr = (
        prices["iqr_q3"]
        - prices["iqr_q1"]
    )

    prices["iqr_lower"] = (
        prices["iqr_q1"] - 1.5 * iqr
    )

    prices["iqr_upper"] = (
        prices["iqr_q3"] + 1.5 * iqr
    )

    prices["outlier_iqr"] = (
        (
            prices["daily_return"]
            < prices["iqr_lower"]
        )
        |
        (
            prices["daily_return"]
            > prices["iqr_upper"]
        )
    ).fillna(False)

    # -----------------------------------------------
    # Combined diagnostic flag
    # -----------------------------------------------

    prices["is_outlier"] = (
        prices["outlier_rolling_z"]
        | prices["outlier_iqr"]
    )

    # Outliers are retained.
    # No automatic deletion or winsorization.
    # Earnings-date verification is not yet connected.

    return prices


# ---------------------------------------------------------
# 9. MACRO CLEANING
# ---------------------------------------------------------

def clean_macro_data(macro):

    macro = macro.copy()

    macro["Date"] = pd.to_datetime(
        macro["Date"]
    ).dt.normalize()

    macro = macro.sort_values(
        "Date"
    )

    macro = macro.drop_duplicates(
        subset=["Date"],
        keep="last",
    )

    # Daily Treasury yields:
    # This is a preliminary observation-date cleanup.
    #
    # NOTE:
    # Forward filling here is not yet the final
    # NYSE-session-aligned macro transformation.

    for column in ["DGS10", "DGS3MO"]:

        if column in macro.columns:

            macro[column] = macro[column].ffill(
                limit=MACRO_FFILL_LIMIT
            )

    # CPI and UNRATE are deliberately not forward-filled.
    #
    # Observation dates are not publication dates.
    # A separate point-in-time availability dataset
    # is required before these values enter model features.

    macro["macro_publication_dates_verified"] = False

    return macro.reset_index(drop=True)


# ---------------------------------------------------------
# 10. NEWS CLEANING
# ---------------------------------------------------------

def clean_news_data(news):

    news = news.copy()

    if "published_at_utc" in news.columns:

        news["published_at_utc"] = pd.to_datetime(
            news["published_at_utc"],
            utc=True,
            errors="coerce",
        )

    if (
        "news_scope" in news.columns
        and "ticker" in news.columns
    ):

        # Missing ticker is acceptable for market-wide news.
        invalid_company_news = (
            (news["news_scope"] == "company")
            & news["ticker"].isna()
        )

        news = news[
            ~invalid_company_news
        ].copy()

    return news.reset_index(drop=True)


# ---------------------------------------------------------
# 11. PANDERA VALIDATION
# ---------------------------------------------------------

def validate_price_schema(prices):

    schema = pa.DataFrameSchema(
        {
            "Date": pa.Column(
                pa.DateTime,
                nullable=False,
            ),

            "Ticker": pa.Column(
                str,
                nullable=False,
            ),

            "Open": pa.Column(
                float,
                nullable=True,
                coerce=True,
            ),

            "High": pa.Column(
                float,
                nullable=True,
                coerce=True,
            ),

            "Low": pa.Column(
                float,
                nullable=True,
                coerce=True,
            ),

            "Close": pa.Column(
                float,
                nullable=True,
                coerce=True,
            ),

            "is_synthetic": pa.Column(
                bool,
                nullable=False,
            ),
        },
        strict=False,
        coerce=True,
    )

    return schema.validate(
        prices,
        lazy=True,
    )


# ---------------------------------------------------------
# 12. DATA QUALITY REPORT
# ---------------------------------------------------------

def load_sec_verification_summary(run_id):
    """
    Load SEC earnings cross-check statistics for this processed run.
    Never treats missing SEC evidence as successful verification.
    """

    run_dir = PROCESSED_ROOT / run_id

    events_path = run_dir / "sec_earnings_events.parquet"
    crosscheck_path = run_dir / "sec_outlier_earnings_crosscheck.parquet"

    if not events_path.exists() or not crosscheck_path.exists():
        return {
            "status": "NOT RUN",
            "events": 0,
            "companies": 0,
            "checked": 0,
            "matched": 0,
            "unmatched": 0,
        }

    try:
        events = pd.read_parquet(events_path)
        crosscheck = pd.read_parquet(crosscheck_path)

        required_event_columns = {"symbol"}
        required_crosscheck_columns = {"earnings_match"}

        if not required_event_columns.issubset(events.columns):
            raise ValueError("SEC events file is missing required columns.")

        if not required_crosscheck_columns.issubset(crosscheck.columns):
            raise ValueError("SEC cross-check file is missing required columns.")

        checked = len(crosscheck)
        matched = int(
            crosscheck["earnings_match"].fillna(False).astype(bool).sum()
        )

        return {
            "status": "PARTIAL",
            "events": len(events),
            "companies": int(events["symbol"].nunique()),
            "checked": checked,
            "matched": matched,
            "unmatched": checked - matched,
        }

    except Exception as exc:
        logger.warning(
            "Could not load SEC verification results for %s: %s",
            run_id,
            exc,
        )

        return {
            "status": "INVALID",
            "events": 0,
            "companies": 0,
            "checked": 0,
            "matched": 0,
            "unmatched": 0,
        }


def generate_quality_report(
    run_id,
    rows_in,
    prices,
    macro,
    news,
    duplicate_prices,
    duplicate_news,
    invalid_ohlc,
    calendar_exceptions,
    unresolved_gaps,
    gaps_filled,
    outlier_count,
    sessions,
):

    missing_price_rows = int(
        prices["Close"].isna().sum()
    )

    duplicate_output_rows = int(
        prices.duplicated(PRICE_KEY).sum()
    )

    expected_rows = (
        prices["Ticker"].nunique()
        * len(sessions)
    )

    actual_rows = len(prices)

    price_coverage = (
        100 * actual_rows / expected_rows
        if expected_rows
        else 0
    )

    quality_pass = (
        missing_price_rows == 0
        and duplicate_output_rows == 0
        and invalid_ohlc == 0
        and len(unresolved_gaps) == 0
        and actual_rows == expected_rows
    )

    sec = load_sec_verification_summary(run_id)

    report = f"""# Stock AI System - Data Quality Report

**Run ID:** {run_id}

**Generated:** {datetime.now(timezone.utc).isoformat()}

## Overall result

**Status:** {"PASS" if quality_pass else "FAIL"}

## Price dataset

| Metric | Result |
|---|---:|
| Input price rows | {rows_in:,} |
| Output price rows | {actual_rows:,} |
| Expected rows | {expected_rows:,} |
| Instruments | {prices["Ticker"].nunique()} |
| NYSE sessions | {len(sessions):,} |
| Price calendar coverage | {price_coverage:.4f}% |
| Duplicate rows removed | {duplicate_prices:,} |
| Invalid OHLC rows quarantined | {invalid_ohlc:,} |
| Calendar exceptions quarantined | {len(calendar_exceptions):,} |
| Short-gap synthetic rows | {gaps_filled:,} |
| Unresolved gap rows | {len(unresolved_gaps):,} |
| Missing Close values | {missing_price_rows:,} |
| Duplicate output rows | {duplicate_output_rows:,} |

## Outlier detection

| Metric | Result |
|---|---:|
| Outlier rows flagged | {outlier_count:,} |
| Rolling window | {ROLLING_WINDOW} sessions |
| Minimum historical observations | {ROLLING_MIN_PERIODS} |
| Rolling z-score threshold | 3 |
| IQR threshold | 1.5 x IQR |
| Historical reference data | Previous observations only |
| Automatic winsorization | Disabled |
| Earnings-date verification | {sec['status']} |

Outliers are retained. Extreme price movements may be genuine market events.
No observation is winsorized without independent evidence of a data error.

## SEC earnings cross-check

| Metric | Result |
|---|---:|
| Verification status | {sec["status"]} |
| SEC filing events | {sec["events"]:,} |
| Companies represented | {sec["companies"]} |
| Outlier observations checked | {sec["checked"]:,} |
| Temporally matched observations | {sec["matched"]:,} |
| Unmatched observations | {sec["unmatched"]:,} |

SEC matching uses filing-based event dates and a one-NYSE-session
matching window. Temporal proximity does not establish causation.
SEC filing coverage is not guaranteed to include every earnings event.
Unmatched observations remain unverified, not necessarily unexplained.

## Macro dataset

| Series | Missing observations |
|---|---:|
| DGS10 | {macro["DGS10"].isna().sum() if "DGS10" in macro else "N/A"} |
| DGS3MO | {macro["DGS3MO"].isna().sum() if "DGS3MO" in macro else "N/A"} |
| CPIAUCSL | {macro["CPIAUCSL"].isna().sum() if "CPIAUCSL" in macro else "N/A"} |
| UNRATE | {macro["UNRATE"].isna().sum() if "UNRATE" in macro else "N/A"} |

Treasury yields currently use a forward-fill limit of
{MACRO_FFILL_LIMIT} observations in the raw observation-date dataset.

CPI and unemployment have not been forward-filled because their actual
publication/availability dates have not yet been verified.

## News dataset

| Metric | Result |
|---|---:|
| Output news rows | {len(news):,} |
| Duplicate IDs removed | {duplicate_news:,} |
| Missing ticker values | {news["ticker"].isna().sum() if "ticker" in news else "N/A"} |

Missing ticker values are acceptable for market-wide news.

## Exit gates

| Gate | Result |
|---|---|
| Zero missing price values | {"PASS" if missing_price_rows == 0 else "FAIL"} |
| Zero duplicate output rows | {"PASS" if duplicate_output_rows == 0 else "FAIL"} |
| Zero invalid OHLC rows in accepted panel | {"PASS" if invalid_ohlc == 0 else "FAIL"} |
| No unresolved long gaps | {"PASS" if len(unresolved_gaps) == 0 else "FAIL"} |
| Full expected calendar coverage | {"PASS" if actual_rows == expected_rows else "FAIL"} |

**Important:** A PASS here applies only to the price-panel cleaning gates.
Macro release-date verification and SEC earnings-event coverage are
separate research-readiness tasks. SEC temporal matches are not proof
that an earnings announcement caused a price movement.
"""

    report_path = (
        REPORT_ROOT / f"data_quality_{run_id}.md"
    )

    report_path.write_text(
        report,
        encoding="utf-8",
    )

    return report_path, quality_pass


# ---------------------------------------------------------
# 13. MAIN CLEANING PIPELINE
# ---------------------------------------------------------

def run_cleaning():

    logger.info(
        "Starting Phase 2 cleaning pipeline"
    )

    (
        manifest,
        raw_run_dir,
        prices,
        macro,
        news,
    ) = load_latest_raw_run()

    run_id = (
        datetime.now(timezone.utc)
        .strftime("%Y%m%dT%H%M%SZ")
    )

    rows_in = len(prices)

    logger.info(
        "Raw run: %s",
        manifest["run_id"],
    )

    # -----------------------------------------------
    # Normalize dates
    # -----------------------------------------------

    prices["Date"] = pd.to_datetime(
        prices["Date"]
    ).dt.normalize()

    macro["Date"] = pd.to_datetime(
        macro["Date"]
    ).dt.normalize()

    # -----------------------------------------------
    # Duplicate handling
    # -----------------------------------------------

    prices, duplicate_prices = remove_duplicate_prices(
        prices
    )

    news, duplicate_news = remove_duplicate_news(
        news
    )

    # -----------------------------------------------
    # Invalid OHLC quarantine
    # -----------------------------------------------

    invalid_mask = find_invalid_ohlc(
        prices
    )

    invalid_ohlc_rows = prices[
        invalid_mask
    ].copy()

    invalid_ohlc_rows["quarantine_reason"] = (
        "OHLC invariant violation or invalid price"
    )

    prices = prices[
        ~invalid_mask
    ].copy()

    invalid_ohlc_count = len(
        invalid_ohlc_rows
    )

    # -----------------------------------------------
    # Exchange sessions
    # -----------------------------------------------

    sessions = get_exchange_sessions(
        prices["Date"].min(),
        prices["Date"].max(),
    )

    # -----------------------------------------------
    # Calendar alignment and gap handling
    # -----------------------------------------------

    (
        prices,
        calendar_exceptions,
        unresolved_gaps,
        gaps_filled,
    ) = align_prices_to_calendar(
        prices,
        sessions,
    )

    # -----------------------------------------------
    # Point-in-time outlier detection
    # -----------------------------------------------

    prices = flag_price_outliers(
        prices
    )

    # -----------------------------------------------
    # Macro and news cleaning
    # -----------------------------------------------

    macro = clean_macro_data(
        macro
    )

    news = clean_news_data(
        news
    )

    # -----------------------------------------------
    # Structural validation
    # -----------------------------------------------

    validate_price_schema(
        prices
    )

    # -----------------------------------------------
    # Output directories
    # -----------------------------------------------

    processed_dir = (
        PROCESSED_ROOT / run_id
    )

    quarantine_dir = (
        QUARANTINE_ROOT / run_id
    )

    processed_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    quarantine_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -----------------------------------------------
    # Save cleaned datasets
    # -----------------------------------------------

    prices.to_parquet(
        processed_dir / "clean_prices.parquet",
        index=False,
    )

    macro.to_parquet(
        processed_dir / "clean_macro.parquet",
        index=False,
    )

    news.to_parquet(
        processed_dir / "clean_news.parquet",
        index=False,
    )

    # -----------------------------------------------
    # Save quarantine datasets
    # -----------------------------------------------

    invalid_ohlc_rows.to_parquet(
        quarantine_dir / "invalid_ohlc.parquet",
        index=False,
    )

    calendar_exceptions.to_parquet(
        quarantine_dir / "calendar_exceptions.parquet",
        index=False,
    )

    unresolved_gaps.to_parquet(
        quarantine_dir / "unresolved_price_gaps.parquet",
        index=False,
    )

    # -----------------------------------------------
    # Generate data-quality report
    # -----------------------------------------------

    report_path, quality_pass = generate_quality_report(
        run_id=run_id,
        rows_in=rows_in,
        prices=prices,
        macro=macro,
        news=news,
        duplicate_prices=duplicate_prices,
        duplicate_news=duplicate_news,
        invalid_ohlc=invalid_ohlc_count,
        calendar_exceptions=calendar_exceptions,
        unresolved_gaps=unresolved_gaps,
        gaps_filled=gaps_filled,
        outlier_count=int(
            prices["is_outlier"].sum()
        ),
        sessions=sessions,
    )

    # -----------------------------------------------
    # Execution summary
    # -----------------------------------------------

    logger.info("Cleaning finished")

    logger.info(
        "Run ID: %s",
        run_id,
    )

    logger.info(
        "Price rows in: %s",
        rows_in,
    )

    logger.info(
        "Price rows out: %s",
        len(prices),
    )

    logger.info(
        "Synthetic gap rows: %s",
        gaps_filled,
    )

    logger.info(
        "Outliers flagged: %s",
        int(prices["is_outlier"].sum()),
    )

    logger.info(
        "Report: %s",
        report_path,
    )

    logger.info(
        "Quality status: %s",
        "PASS" if quality_pass else "FAIL",
    )

    if not quality_pass:

        raise RuntimeError(
            "Phase 2 quality gates failed. "
            "Inspect the report and quarantine files."
        )

    return run_id


# ---------------------------------------------------------
# 14. ENTRY POINT
# ---------------------------------------------------------

if __name__ == "__main__":

    run_cleaning()