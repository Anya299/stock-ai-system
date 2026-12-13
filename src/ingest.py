"""
STOCK AI SYSTEM
PHASE 1: DATA INGESTION ENGINE

Sources:
    Yahoo Finance
    FRED
    Finnhub

Output:
    Immutable Parquet datasets
    SHA-256 manifest
    Download metadata
    Local cache

Run:
    python -m src.ingest
    python -m src.ingest --refresh
"""

import argparse
import hashlib
import json
import logging
import os
import random
import time

from datetime import datetime, timedelta, timezone
from io import StringIO
from pathlib import Path

import pandas as pd
import requests
import yaml
import yfinance as yf


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

CONFIG_PATH = ROOT / "config.yaml"

RAW_DIR = ROOT / "data" / "raw"

CACHE_DIR = ROOT / ".cache" / "ingestion"

ENV_PATH = ROOT / ".env"


# --------------------------------------------------
# LOGGING
# --------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

logger = logging.getLogger("stock_ai_ingestion")


# --------------------------------------------------
# ENVIRONMENT VARIABLES
# --------------------------------------------------

def load_env():

    if not ENV_PATH.exists():
        return

    for line in ENV_PATH.read_text(
        encoding="utf-8"
    ).splitlines():

        line = line.strip()

        if not line or line.startswith("#"):
            continue

        if "=" not in line:
            continue

        key, value = line.split("=", 1)

        os.environ.setdefault(
            key.strip(),
            value.strip().strip('"').strip("'")
        )


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

def load_config():

    with open(
        CONFIG_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        return yaml.safe_load(file)


# --------------------------------------------------
# UTILITIES
# --------------------------------------------------

def utc_now():

    return datetime.now(timezone.utc)


def timestamp():

    return utc_now().strftime("%Y%m%dT%H%M%SZ")


def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def retry_request(function, retries=3, delay=2):

    last_error = None

    for attempt in range(retries):

        try:

            return function()

        except Exception as error:

            last_error = error

            wait = delay * (2 ** attempt)

            wait += random.uniform(0, 0.5)

            logger.warning(
                "Attempt %s/%s failed: %s",
                attempt + 1,
                retries,
                error
            )

            if attempt < retries - 1:

                time.sleep(wait)

    raise RuntimeError(
        f"All retries failed: {last_error}"
    )


# --------------------------------------------------
# CACHE
# --------------------------------------------------

def cache_path(name):

    CACHE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    return CACHE_DIR / f"{name}.parquet"


def load_or_download(
    name,
    ttl_hours,
    refresh,
    downloader
):

    path = cache_path(name)

    if (
        not refresh
        and path.exists()
    ):

        age = (
            time.time() - path.stat().st_mtime
        ) / 3600

        if age < ttl_hours:

            logger.info(
                "Using cached dataset: %s",
                name
            )

            return pd.read_parquet(path)

    logger.info(
        "Downloading dataset: %s",
        name
    )

    data = downloader()

    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            f"{name} downloader did not return a DataFrame"
        )

    if not data.empty:

        temporary = path.with_suffix(".tmp.parquet")

        data.to_parquet(
            temporary,
            index=False,
            engine="pyarrow",
            compression="snappy"
        )

        temporary.replace(path)

    return data


# --------------------------------------------------
# YAHOO FINANCE
# --------------------------------------------------

def download_price_data(
    ticker,
    start_date,
    end_date,
    interval,
    retries,
    delay
):

    def downloader():

        end_exclusive = (
            pd.Timestamp(end_date)
            + pd.Timedelta(days=1)
        ).strftime("%Y-%m-%d")

        data = yf.download(
            ticker,
            start=start_date,
            end=end_exclusive,
            interval=interval,
            auto_adjust=False,
            actions=True,
            progress=False,
            threads=False,
            timeout=30
        )

        if data is None or data.empty:

            raise ValueError(
                f"No data returned for {ticker}"
            )

        if isinstance(
            data.columns,
            pd.MultiIndex
        ):

            flattened = False

            for level in range(
                data.columns.nlevels
            ):

                values = (
                    data.columns
                    .get_level_values(level)
                )

                if ticker in values:

                    other_level = (
                        1 - level
                    )

                    data.columns = (
                        data.columns
                        .get_level_values(other_level)
                    )

                    flattened = True

                    break

            if not flattened:

                data.columns = (
                    data.columns
                    .get_level_values(0)
                )

        data.columns = [
            str(column).strip()
            for column in data.columns
        ]

        data.index = pd.to_datetime(
            data.index
        )

        if data.index.tz is not None:

            data.index = (
                data.index.tz_localize(None)
            )

        data.index.name = "Date"

        required = [
            "Open",
            "High",
            "Low",
            "Close",
            "Adj Close",
            "Volume"
        ]

        missing = [
            column
            for column in required
            if column not in data.columns
        ]

        if missing:

            raise ValueError(
                f"{ticker}: Missing columns {missing}"
            )

        optional = [
            column
            for column in [
                "Dividends",
                "Stock Splits"
            ]
            if column in data.columns
        ]

        data = data[
            required + optional
        ].copy()

        data = data.reset_index()

        data["Ticker"] = ticker

        data["Source"] = "Yahoo Finance"

        return data

    return retry_request(
        downloader,
        retries,
        delay
    )


# --------------------------------------------------
# FRED MACROECONOMIC DATA
# --------------------------------------------------

def download_fred_data(
    series,
    start_date,
    end_date,
    retries,
    delay
):
    """
    Download FRED series individually.

    Individual requests prevent mixed-frequency
    series from returning ZIP archives.
    """

    frames = []

    for series_id in series:

        logger.info(
            "Downloading FRED series: %s",
            series_id
        )

        def downloader(series_id=series_id):

            url = (
                "https://fred.stlouisfed.org/graph/fredgraph.csv"
            )

            params = {
                "id": series_id,
                "cosd": start_date,
                "coed": end_date
            }

            response = requests.get(
                url,
                params=params,
                timeout=45
            )

            response.raise_for_status()

            content = response.content

            # Reject ZIP responses and unexpected content.
            if content.startswith(b"PK"):
                raise ValueError(
                    f"FRED returned ZIP instead of CSV "
                    f"for {series_id}"
                )

            if content.lstrip().startswith(b"<"):
                raise ValueError(
                    f"FRED returned HTML for {series_id}"
                )

            data = pd.read_csv(
                StringIO(response.text)
            )

            if data.empty:
                raise ValueError(
                    f"No observations for {series_id}"
                )

            date_column = data.columns[0]

            data = data.rename(
                columns={
                    date_column: "Date"
                }
            )

            if series_id not in data.columns:
                raise ValueError(
                    f"Expected {series_id} column missing. "
                    f"Received: {data.columns.tolist()}"
                )

            data["Date"] = pd.to_datetime(
                data["Date"],
                errors="coerce"
            )

            data[series_id] = pd.to_numeric(
                data[series_id],
                errors="coerce"
            )

            data = data.dropna(
                subset=["Date"]
            )

            return data[["Date", series_id]]

        result = retry_request(
            downloader,
            retries,
            delay
        )

        logger.info(
            "FRED SUCCESS: %s (%s observations)",
            series_id,
            len(result)
        )

        frames.append(result)

    # Merge different-frequency observations by date.
    merged = frames[0]

    for frame in frames[1:]:

        merged = merged.merge(
            frame,
            on="Date",
            how="outer"
        )

    merged = merged.sort_values(
        "Date"
    ).reset_index(drop=True)

    merged["Source"] = "FRED"

    return merged


# --------------------------------------------------
# FINNHUB NEWS
# --------------------------------------------------

def finnhub_request(
    endpoint,
    params,
    api_key,
    retries,
    delay
):

    def downloader():

        response = requests.get(
            f"https://finnhub.io/api/v1/{endpoint}",
            params={
                **params,
                "token": api_key
            },
            timeout=30
        )

        response.raise_for_status()

        result = response.json()

        if not isinstance(result, list):

            raise ValueError(
                f"Unexpected Finnhub response: {result}"
            )

        return result

    return retry_request(
        downloader,
        retries,
        delay
    )


def normalize_news(
    records,
    scope,
    ticker=None
):

    if not records:

        return pd.DataFrame()

    data = pd.DataFrame(records)

    if "datetime" not in data.columns:

        raise ValueError(
            "News records have no publication timestamp"
        )

    data["published_at_utc"] = pd.to_datetime(
        data["datetime"],
        unit="s",
        utc=True,
        errors="coerce"
    )

    data["news_scope"] = scope

    data["ticker"] = ticker

    data["source_api"] = "Finnhub"

    return data


def download_news(
    universe,
    start_date,
    end_date,
    api_key,
    retries,
    delay,
    ttl_hours,
    refresh
):

    if not api_key:

        raise RuntimeError(
            "FINNHUB_API_KEY missing. "
            "Add it to the local .env file."
        )

    frames = []

    # Finnhub documents one year of historical
    # company news on its free tier.

    historical_start = max(
        pd.Timestamp(start_date).date(),
        (utc_now() - timedelta(days=365)).date()
    )

    historical_end = pd.Timestamp(
        end_date
    ).date()

    for ticker in universe:

        cache_name = f"news_company_{ticker}"

        def fetch_company(ticker=ticker):

            records = finnhub_request(
                "company-news",
                {
                    "symbol": ticker,
                    "from": historical_start.isoformat(),
                    "to": historical_end.isoformat()
                },
                api_key,
                retries,
                delay
            )

            return normalize_news(
                records,
                "company",
                ticker
            )

        company_data = load_or_download(
            cache_name,
            ttl_hours,
            refresh,
            fetch_company
        )

        frames.append(company_data)

        # Stay comfortably below API rate limits.
        time.sleep(1.1)

    def fetch_market():

        records = finnhub_request(
            "news",
            {
                "category": "general"
            },
            api_key,
            retries,
            delay
        )

        return normalize_news(
            records,
            "market",
            None
        )

    market_data = load_or_download(
        "news_market_general",
        ttl_hours,
        refresh,
        fetch_market
    )

    frames.append(market_data)

    valid_frames = [
        frame
        for frame in frames
        if not frame.empty
    ]

    if not valid_frames:

        return pd.DataFrame()

    result = pd.concat(
        valid_frames,
        ignore_index=True
    )

    result = result.drop_duplicates(
        subset=["id"],
        keep="first"
    )

    result = result.sort_values(
        "published_at_utc"
    )

    return result


# --------------------------------------------------
# IMMUTABLE PARQUET OUTPUT
# --------------------------------------------------

def save_parquet(
    data,
    folder,
    filename,
    source
):

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    path = folder / filename

    data.to_parquet(
        path,
        index=False,
        engine="pyarrow",
        compression="snappy"
    )

    return {
        "dataset": filename,
        "source": source,
        "path": str(path.relative_to(ROOT)),
        "downloaded_at": utc_now().isoformat(),
        "row_count": len(data),
        "column_count": len(data.columns),
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
        "format": "parquet",
        "status": "success"
    }


# --------------------------------------------------
# MAIN PIPELINE
# --------------------------------------------------

def run_ingestion(refresh=False):

    load_env()

    config = load_config()

    data_config = config["data"]

    ingestion_config = config["ingestion"]

    cache_config = config["cache"]

    news_config = config["news"]

    start_date = data_config["start_date"]

    end_date = data_config["end_date"]

    if end_date == "today":

        end_date = utc_now().date().isoformat()

    universe = data_config["universe"]

    benchmark = data_config["benchmark"]

    vix = data_config["volatility_index"]

    tickers = universe + [
        benchmark,
        vix
    ]

    retries = ingestion_config["retries"]

    delay = ingestion_config[
        "initial_retry_delay_seconds"
    ]

    run_id = timestamp()

    run_dir = RAW_DIR / run_id

    if run_dir.exists():

        raise FileExistsError(
            f"Ingestion run already exists: {run_dir}"
        )

    run_dir.mkdir(
        parents=True
    )

    logger.info("=" * 55)

    logger.info("STOCK AI DATA INGESTION")

    logger.info("Run ID: %s", run_id)

    logger.info("Start date: %s", start_date)

    logger.info("End date: %s", end_date)

    logger.info("Total instruments: %s", len(tickers))

    logger.info("=" * 55)

    # ----------------------------------------------
    # PRICE DATA
    # ----------------------------------------------

    price_frames = []

    price_failures = []

    price_ttl = cache_config[
        "price_ttl_hours"
    ]

    for ticker in tickers:

        try:

            safe_name = (
                ticker.replace("^", "")
                .replace(".", "_")
            )

            data = load_or_download(
                f"price_{safe_name}",
                price_ttl,
                refresh,
                lambda ticker=ticker:
                    download_price_data(
                        ticker,
                        start_date,
                        end_date,
                        data_config["interval"],
                        retries,
                        delay
                    )
            )

            if data.empty:

                raise ValueError(
                    f"Empty price data for {ticker}"
                )

            price_frames.append(data)

            logger.info(
                "PRICE SUCCESS: %s (%s rows)",
                ticker,
                len(data)
            )

        except Exception as error:

            logger.exception(
                "PRICE FAILURE: %s",
                ticker
            )

            price_failures.append({
                "ticker": ticker,
                "error": str(error)
            })

    if not price_frames:

        raise RuntimeError(
            "No price datasets were downloaded."
        )

    prices = pd.concat(
        price_frames,
        ignore_index=True
    )

    prices = prices.sort_values(
        ["Ticker", "Date"]
    )

    price_metadata = save_parquet(
        prices,
        run_dir / "prices",
        "prices.parquet",
        "Yahoo Finance"
    )

    # ----------------------------------------------
    # FRED DATA
    # ----------------------------------------------

    macro_series = config["macro"]["series"]

    macro = load_or_download(
        "fred_macro",
        cache_config["macro_ttl_hours"],
        refresh,
        lambda: download_fred_data(
            macro_series,
            start_date,
            end_date,
            retries,
            delay
        )
    )

    macro_metadata = save_parquet(
        macro,
        run_dir / "macro",
        "fred.parquet",
        "FRED"
    )

    # ----------------------------------------------
    # NEWS DATA
    # ----------------------------------------------

    news_metadata = None

    news_failures = []

    if news_config["enabled"]:

        api_key = os.getenv(
            "FINNHUB_API_KEY"
        )

        try:

            news = download_news(
                universe,
                start_date,
                end_date,
                api_key,
                retries,
                delay,
                cache_config["news_ttl_hours"],
                refresh
            )

            news_metadata = save_parquet(
                news,
                run_dir / "news",
                "news.parquet",
                "Finnhub"
            )

        except Exception as error:

            logger.exception(
                "NEWS INGESTION FAILED"
            )

            news_failures.append(
                str(error)
            )

    # ----------------------------------------------
    # MANIFEST
    # ----------------------------------------------

    datasets = [
        price_metadata,
        macro_metadata
    ]

    if news_metadata:

        datasets.append(news_metadata)

    expected_instruments = set(tickers)

    downloaded_instruments = set(
        prices["Ticker"].unique()
    )

    missing_instruments = sorted(
        expected_instruments - downloaded_instruments
    )

    news_coverage = {
        "provider": "Finnhub",
        "company_news_start": max(
            pd.Timestamp(start_date).date(),
            (utc_now() - timedelta(days=365)).date()
        ).isoformat(),
        "company_news_end": end_date,
        "market_news": "Latest general market news only",
        "limitation": (
            "Finnhub free tier provides one year of "
            "historical company news; general market "
            "news endpoint provides latest news."
        )
    }

    status = (
        "success"
        if (
            not price_failures
            and not news_failures
            and not missing_instruments
            and news_metadata is not None
        )
        else "partial"
    )

    manifest = {
        "project": config["project"]["name"],
        "run_id": run_id,
        "created_at_utc": utc_now().isoformat(),
        "status": status,
        "date_range": {
            "start": start_date,
            "end": end_date
        },
        "expected_instruments": sorted(
            expected_instruments
        ),
        "downloaded_instruments": sorted(
            downloaded_instruments
        ),
        "missing_instruments": missing_instruments,
        "price_failures": price_failures,
        "news_failures": news_failures,
        "news_coverage": news_coverage,
        "datasets": datasets
    }

    manifest_path = run_dir / "manifest.json"

    with open(
        manifest_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4,
            default=str
        )

    logger.info("=" * 55)

    logger.info("INGESTION FINISHED")

    logger.info("Status: %s", status)

    logger.info(
        "Price rows: %s",
        len(prices)
    )

    logger.info(
        "Macro rows: %s",
        len(macro)
    )

    logger.info(
        "News rows: %s",
        0 if news_metadata is None
        else news_metadata["row_count"]
    )

    logger.info(
        "Manifest: %s",
        manifest_path
    )

    logger.info("=" * 55)

    if status != "success":

        raise RuntimeError(
            "Phase 1 ingestion is incomplete. "
            "Inspect manifest.json for failures."
        )

    return manifest


# --------------------------------------------------
# COMMAND LINE
# --------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Stock AI System Data Ingestion"
    )

    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Bypass cache and download fresh data"
    )

    args = parser.parse_args()

    run_ingestion(
        refresh=args.refresh
    )