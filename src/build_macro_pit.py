import os
import re
import bisect
from pathlib import Path
from datetime import date

import numpy as np
import pandas as pd
import requests
import pandas_market_calendars as mcal


ROOT = Path(".")
SYMBOLS = ["CPIAUCSL", "UNRATE"]
TREASURY = ["DGS10", "DGS3MO"]


def load_env():
    for line in open(".env", encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ[key.strip()] = value.strip().strip('"').strip("'")

    token = os.environ.get("FRED_API_KEY")
    if not token:
        raise RuntimeError("FRED_API_KEY was not found in .env")
    return token


def latest_directory(path):
    folders = sorted(p for p in path.iterdir() if p.is_dir())
    if not folders:
        raise RuntimeError(f"No run directories found in {path}")
    return folders[-1]


def fetch_vintages(series, token, start, end):
    response = requests.get(
        "https://api.stlouisfed.org/fred/series/observations",
        params={
            "series_id": series,
            "api_key": token,
            "file_type": "json",
            "output_type": 3,
            "realtime_start": start,
            "realtime_end": date.today().isoformat(),
            "observation_start": start,
            "observation_end": end,
            "limit": 100000,
        },
        timeout=60,
    )
    response.raise_for_status()
    payload = response.json()

    if "observations" not in payload:
        raise RuntimeError(f"Unexpected FRED response for {series}")

    pattern = re.compile(rf"^{re.escape(series)}_(\d{{8}})$")
    observations = []

    for row in payload["observations"]:
        observation_date = pd.Timestamp(row["date"]).normalize()
        versions = []

        for key, value in row.items():
            match = pattern.match(key)
            if not match or value in (None, "", "."):
                continue

            vintage_date = pd.to_datetime(
                match.group(1), format="%Y%m%d"
            ).normalize()

            try:
                numeric_value = float(value)
            except (TypeError, ValueError):
                continue

            versions.append((vintage_date, numeric_value))

        versions.sort(key=lambda item: item[0])

        if versions:
            observations.append((observation_date, versions))

    return observations


def build_monthly_pit(series, observations, sessions):
    output = []

    availability = []
    for observation_date, versions in observations:
        mapped = []

        for vintage_date, value in versions:
            # A vintage is used from the next NYSE session onward.
            session_position = int(
                sessions.searchsorted(vintage_date, side="right")
            )
            if session_position < len(sessions):
                mapped.append((session_position, vintage_date, value))

        if mapped:
            availability.append((observation_date, mapped))

    for session_position, session_date in enumerate(sessions):
        latest_observation = None
        latest_value = np.nan
        latest_vintage = pd.NaT

        for observation_date, versions in availability:
            positions = [item[0] for item in versions]
            index = bisect.bisect_right(
                positions, session_position
            ) - 1

            if index < 0:
                continue

            _, vintage_date, value = versions[index]

            if (
                latest_observation is None
                or observation_date > latest_observation
            ):
                latest_observation = observation_date
                latest_value = value
                latest_vintage = vintage_date

        output.append({
            "Date": session_date,
            series: latest_value,
            f"{series}_observation_date": latest_observation,
            f"{series}_vintage_date": latest_vintage,
        })

    return pd.DataFrame(output)


def build_treasury(raw_macro, sessions, series):
    source = raw_macro[["Date", series]].copy()
    source["Date"] = pd.to_datetime(source["Date"]).dt.normalize()
    source[series] = pd.to_numeric(source[series], errors="coerce")
    source = source.dropna(subset=[series]).sort_values("Date")
    source = source.drop_duplicates("Date", keep="last")

    events = []

    for _, row in source.iterrows():
        observation_date = row["Date"]

        # Conservative: daily Treasury observations become usable
        # on the next NYSE session.
        available_position = int(
            sessions.searchsorted(observation_date, side="right")
        )

        if available_position < len(sessions):
            events.append((
                available_position,
                observation_date,
                float(row[series])
            ))

    events.sort(key=lambda item: item[0])

    values = []
    observation_dates = []
    last_event = None
    event_index = 0

    for session_position, session_date in enumerate(sessions):
        while (
            event_index < len(events)
            and events[event_index][0] <= session_position
        ):
            last_event = events[event_index]
            event_index += 1

        if last_event is None:
            values.append(np.nan)
            observation_dates.append(pd.NaT)
            continue

        available_position, observation_date, value = last_event
        age = session_position - available_position

        if age <= 3:
            values.append(value)
            observation_dates.append(observation_date)
        else:
            values.append(np.nan)
            observation_dates.append(pd.NaT)

    return pd.DataFrame({
        "Date": sessions,
        series: values,
        f"{series}_observation_date": observation_dates,
    })


def main():
    token = load_env()

    raw_dir = latest_directory(ROOT / "data" / "raw")
    processed_dir = latest_directory(ROOT / "data" / "processed")

    raw_macro_path = raw_dir / "macro" / "fred.parquet"
    prices_path = processed_dir / "clean_prices.parquet"

    if not raw_macro_path.exists():
        raise FileNotFoundError(raw_macro_path)
    if not prices_path.exists():
        raise FileNotFoundError(prices_path)

    raw_macro = pd.read_parquet(raw_macro_path)
    prices = pd.read_parquet(prices_path)

    prices["Date"] = pd.to_datetime(prices["Date"]).dt.normalize()
    start = prices["Date"].min()
    end = prices["Date"].max()

    calendar = mcal.get_calendar("NYSE")
    sessions = calendar.schedule(
        start_date=start,
        end_date=end
    ).index.tz_localize(None).normalize()

    print("RAW RUN:", raw_dir.name)
    print("PROCESSED RUN:", processed_dir.name)
    print("PRICE DATE RANGE:", start.date(), "to", end.date())
    print("NYSE SESSIONS:", len(sessions))

    monthly_frames = []

    for series in SYMBOLS:
        print("FETCHING FRED VINTAGES:", series)
        observations = fetch_vintages(
            series,
            token,
            start.strftime("%Y-%m-%d"),
            end.strftime("%Y-%m-%d"),
        )

        frame = build_monthly_pit(series, observations, sessions)
        monthly_frames.append(frame)

        print(
            series,
            "observation records:", len(observations),
            "| available values:", int(frame[series].notna().sum())
        )

    result = monthly_frames[0]

    for frame in monthly_frames[1:]:
        result = result.merge(frame, on="Date", how="outer")

    for series in TREASURY:
        print("ALIGNING TREASURY SERIES:", series)
        treasury_frame = build_treasury(raw_macro, sessions, series)
        result = result.merge(treasury_frame, on="Date", how="left")

    result = result.sort_values("Date").reset_index(drop=True)

    output_path = processed_dir / "macro_pit.parquet"
    result.to_parquet(output_path, index=False)

    report = [
        "# Point-in-Time Macro Dataset Audit",
        "",
        f"Processed run: {processed_dir.name}",
        f"Raw macro run: {raw_dir.name}",
        f"NYSE sessions: {len(sessions)}",
        f"Date range: {start.date()} to {end.date()}",
        "",
        "## Coverage",
        "",
    ]

    for column in SYMBOLS + TREASURY:
        report.append(
            f"- {column}: {int(result[column].notna().sum())} "
            f"of {len(result)} sessions have values."
        )

    report += [
        "",
        "## Availability methodology",
        "",
        "- CPIAUCSL and UNRATE use FRED output_type=3 vintage history.",
        "- Each vintage becomes available on the next NYSE session.",
        "- Each session uses the latest available vintage for each observation.",
        "- The latest available observation is selected; no backfill is used.",
        "- DGS10 and DGS3MO are shifted to the next NYSE session.",
        "- Treasury values are forward-carried for at most three sessions.",
        "",
        "## Limitations",
        "",
        "- Treasury historical revisions have not been reconstructed.",
        "- Treasury values originate from the downloaded FRED series and may",
        "  reflect revisions made after their original observation dates.",
        "- Earnings coverage is partial; missing API records do not establish",
        "  that a company had no earnings event.",
        "- This dataset does not establish that every feature is fully",
        "  point-in-time verified.",
        "",
        f"Output: {output_path.as_posix()}",
    ]

    report_path = (
        ROOT / "reports" / f"macro_pit_audit_{processed_dir.name}.md"
    )
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text("\n".join(report), encoding="utf-8")

    print("\nMACRO PIT BUILD SUCCESS")
    print("OUTPUT:", output_path)
    print("AUDIT:", report_path)
    print("ROWS:", len(result))
    print("COLUMNS:", len(result.columns))
    print("TREASURY REVISION LIMITATION: DOCUMENTED")


if __name__ == "__main__":
    main()
