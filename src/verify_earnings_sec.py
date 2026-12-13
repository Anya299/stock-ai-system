import re
import json
import time
import requests
import pandas as pd
import pandas_market_calendars as mcal
from pathlib import Path

RUN_ID = "20261205T145030Z"
ROOT = Path(".")
PROCESSED = ROOT / "data" / "processed" / RUN_ID

SYMBOLS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "JPM",
    "TSLA", "META", "WMT", "JNJ", "XOM", "CAT"
]

HEADERS = {
    "User-Agent": "Stock AI System Research ananyashekhar76@gmail.com",
    "Accept-Encoding": "gzip, deflate",
    "Host": "www.sec.gov"
}

DATA_HEADERS = {
    "User-Agent": HEADERS["User-Agent"],
    "Accept-Encoding": "gzip, deflate"
}

START = pd.Timestamp("2015-01-02")
END = pd.Timestamp("2026-12-04")



def get_json(url, headers):
    last_error = None

    for attempt in range(4):
        try:
            response = requests.get(
                url,
                headers=headers,
                timeout=(15, 90)
            )
            response.raise_for_status()
            time.sleep(0.15)
            return response.json()

        except requests.RequestException as exc:
            last_error = exc
            wait = 2 ** attempt
            print(
                f"SEC request failed ({attempt + 1}/4). "
                f"Retrying in {wait}s: {url}"
            )
            time.sleep(wait)

    raise RuntimeError(
        f"SEC request failed after 4 attempts: {url}"
    ) from last_error


def find_company_ciks():
    data = get_json(
        "https://www.sec.gov/files/company_tickers.json",
        HEADERS
    )

    mapping = {}

    for company in data.values():
        ticker = str(company["ticker"]).upper()
        if ticker in SYMBOLS:
            mapping[ticker] = str(company["cik_str"]).zfill(10)

    missing = sorted(set(SYMBOLS) - set(mapping))

    if missing:
        raise RuntimeError(f"SEC ticker mapping missing: {missing}")

    return mapping


def extract_filings(payload, symbol, cik):
    recent = payload.get("filings", {}).get("recent", {})
    if not recent:
        return []

    frame = pd.DataFrame(recent)

    required = [
        "form", "filingDate", "reportDate",
        "accessionNumber", "items"
    ]

    for column in required:
        if column not in frame.columns:
            frame[column] = ""

    frame = frame[
        frame["form"].astype(str).str.startswith("8-K")
    ].copy()

    frame = frame[
        frame["items"].astype(str).str.contains(
            r"(?<!\d)2\.02(?!\d)",
            regex=True,
            na=False
        )
    ].copy()

    results = []

    for _, row in frame.iterrows():
        report_date = pd.to_datetime(
            row["reportDate"], errors="coerce"
        )

        filing_date = pd.to_datetime(
            row["filingDate"], errors="coerce"
        )

        if pd.isna(report_date):
            continue

        if not START <= report_date <= END:
            continue

        results.append({
            "symbol": symbol,
            "cik": cik,
            "report_date": report_date.normalize(),
            "filing_date": filing_date.normalize()
                if pd.notna(filing_date) else pd.NaT,
            "accession_number": row["accessionNumber"],
            "form": row["form"],
            "items": row["items"],
            "source": "SEC_EDGAR_8K_ITEM_2_02"
        })

    return results


def main():
    if not PROCESSED.exists():
        raise FileNotFoundError(PROCESSED)

    prices = pd.read_parquet(
        PROCESSED / "clean_prices.parquet"
    )

    prices["Date"] = pd.to_datetime(
        prices["Date"]
    ).dt.normalize()


    mapping = find_company_ciks()

    checkpoint_dir = PROCESSED / "sec_checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    for symbol in SYMBOLS:
        checkpoint = checkpoint_dir / f"{symbol}.parquet"

        if checkpoint.exists():
            saved = pd.read_parquet(checkpoint)
            print(
                f"RESUMING: {symbol} already completed. "
                f"Saved events: {len(saved)}"
            )
            continue

        cik = mapping[symbol]

        print("\nFETCHING SEC FILINGS:", symbol, cik)

        url = (
            f"https://data.sec.gov/submissions/CIK{cik}.json"
        )

        payload = get_json(url, DATA_HEADERS)

        company_events = extract_filings(
            payload, symbol, cik
        )

        historical_files = (
            payload.get("filings", {}).get("files", [])
        )

        for historical in historical_files:
            file_start = pd.to_datetime(
                historical.get("filingFrom"),
                errors="coerce"
            )
            file_end = pd.to_datetime(
                historical.get("filingTo"),
                errors="coerce"
            )

            if pd.isna(file_start) or pd.isna(file_end):
                continue

            if file_end < START or file_start > END:
                continue

            filename = historical.get("name")

            if not filename:
                continue

            historical_url = (
                f"https://data.sec.gov/submissions/{filename}"
            )

            old_payload = get_json(
                historical_url, DATA_HEADERS
            )

            company_events.extend(
                extract_filings(old_payload, symbol, cik)
            )

        company_frame = pd.DataFrame(
            company_events,
            columns=[
                "symbol", "cik", "report_date",
                "filing_date", "accession_number",
                "form", "items", "source"
            ]
        )

        company_frame = company_frame.drop_duplicates(
            subset=["symbol", "accession_number"]
        )

        # Save immediately after each company finishes.
        company_frame.to_parquet(
            checkpoint,
            index=False
        )

        print(
            f"CHECKPOINT SAVED: {symbol} | "
            f"Events: {len(company_frame)}"
        )

    # Rebuild the combined dataset from completed checkpoints.
    checkpoint_frames = []

    for symbol in SYMBOLS:
        checkpoint = checkpoint_dir / f"{symbol}.parquet"

        if not checkpoint.exists():
            raise RuntimeError(
                f"Missing SEC checkpoint for {symbol}"
            )

        checkpoint_frames.append(
            pd.read_parquet(checkpoint)
        )

    events = pd.concat(
        checkpoint_frames,
        ignore_index=True
    )

    events = events.drop_duplicates(
        subset=["symbol", "accession_number"]
    )

    events = events.sort_values(
        ["symbol", "report_date"]
    ).reset_index(drop=True)

    if events.empty:
        raise RuntimeError(
            "No SEC Item 2.02 records found. "
            "Inspect SEC responses before proceeding."
        )

    events = events.drop_duplicates(
        subset=["symbol", "accession_number"]
    )

    events = events.sort_values(
        ["symbol", "report_date"]
    ).reset_index(drop=True)

    events.to_parquet(
        PROCESSED / "sec_earnings_events.parquet",
        index=False
    )

    calendar = mcal.get_calendar("NYSE")

    sessions = calendar.schedule(
        start_date=prices["Date"].min(),
        end_date=prices["Date"].max()
    ).index.tz_localize(None).normalize()

    positions = {
        session: index
        for index, session in enumerate(sessions)
    }

    events_by_symbol = {}

    for _, event in events.iterrows():
        event_date = event["report_date"]

        if event_date not in positions:
            continue

        events_by_symbol.setdefault(
            event["symbol"], []
        ).append(positions[event_date])

    outliers = prices[
        prices["is_outlier"].fillna(False)
    ].copy()

    matches = []

    for _, row in outliers.iterrows():
        position = positions.get(row["Date"])
        nearest_distance = None
        matched_event = None

        if position is not None:
            for event_position in events_by_symbol.get(
                row["Ticker"], []
            ):
                distance = abs(position - event_position)

                if distance <= 1 and (
                    nearest_distance is None
                    or distance < nearest_distance
                ):
                    nearest_distance = distance
                    matched_event = sessions[event_position]

        matches.append({
            "Date": row["Date"],
            "Ticker": row["Ticker"],
            "Close": row["Close"],
            "SEC_earnings_date": matched_event,
            "session_distance": nearest_distance,
            "earnings_match": matched_event is not None
        })

    crosscheck = pd.DataFrame(matches)

    crosscheck.to_parquet(
        PROCESSED / "sec_outlier_earnings_crosscheck.parquet",
        index=False
    )

    matched = int(
        crosscheck["earnings_match"].sum()
    )

    coverage = events.groupby("symbol").size()

    report = [
        "# SEC Historical Earnings Cross-check",
        "",
        f"Processed run: {RUN_ID}",
        f"Historical period: {START.date()} to {END.date()}",
        "",
        "## SEC filing evidence",
        "",
        f"- Companies queried: {len(SYMBOLS)}",
        f"- Companies with matching filings: {coverage.index.nunique()}",
        f"- Item 2.02 filings: {len(events)}",
        "",
        "## Outlier comparison",
        "",
        f"- Historical flagged observations: {len(outliers)}",
        f"- Outliers within one NYSE session of an SEC event: {matched}",
        f"- Unmatched outliers: {len(outliers) - matched}",
        "",
        "## Methodology and limitations",
        "",
        "- Source: SEC EDGAR company submissions.",
        "- Filing type: Form 8-K containing Item 2.02.",
        "- Event date: SEC reportDate.",
        "- Filing date and accession number are retained for audit.",
        "- Matching window: one NYSE session before or after reportDate.",
        "- SEC filing evidence does not guarantee complete earnings coverage.",
        "- Unmatched observations remain unverified.",
        "- No prices were deleted or winsorized.",
    ]

    report_path = (
        ROOT / "reports" /
        f"sec_earnings_crosscheck_{RUN_ID}.md"
    )

    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    print("\n========== SEC EARNINGS RESULTS ==========")
    print("SEC EVENTS:", len(events))
    print("COMPANIES WITH EVENTS:", coverage.index.nunique(), "/", len(SYMBOLS))
    print("OUTLIERS CHECKED:", len(outliers))
    print("MATCHED OUTLIERS:", matched)
    print("UNMATCHED OUTLIERS:", len(outliers) - matched)
    print("EVENT FILE:", PROCESSED / "sec_earnings_events.parquet")
    print("CROSSCHECK:", PROCESSED / "sec_outlier_earnings_crosscheck.parquet")
    print("REPORT:", report_path)


if __name__ == "__main__":
    main()
