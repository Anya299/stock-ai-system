import pandas as pd
import pytest

from src.sentiment import map_timestamp_to_session


def test_before_market_close_same_session():
    sessions = pd.to_datetime([
        "2026-11-30",
        "2026-12-01",
    ])

    timestamp = pd.Timestamp(
        "2026-11-30 15:59",
        tz="America/New_York",
    )

    result = map_timestamp_to_session(timestamp, sessions)

    assert result == pd.Timestamp("2026-11-30")


def test_exactly_at_market_close_next_session():
    sessions = pd.to_datetime([
        "2026-11-30",
        "2026-12-01",
    ])

    timestamp = pd.Timestamp(
        "2026-11-30 16:00",
        tz="America/New_York",
    )

    result = map_timestamp_to_session(timestamp, sessions)

    assert result == pd.Timestamp("2026-12-01")


def test_after_market_close_next_session():
    sessions = pd.to_datetime([
        "2026-11-30",
        "2026-12-01",
    ])

    timestamp = pd.Timestamp(
        "2026-11-30 18:30",
        tz="America/New_York",
    )

    result = map_timestamp_to_session(timestamp, sessions)

    assert result == pd.Timestamp("2026-12-01")


def test_weekend_maps_to_next_session():
    sessions = pd.to_datetime([
        "2026-11-27",
        "2026-11-30",
        "2026-12-01",
    ])

    timestamp = pd.Timestamp(
        "2026-11-28 10:00",
        tz="America/New_York",
    )

    result = map_timestamp_to_session(timestamp, sessions)

    assert result == pd.Timestamp("2026-11-30")


def test_holiday_maps_to_next_available_session():
    sessions = pd.to_datetime([
        "2026-11-25",
        "2026-11-27",
        "2026-11-30",
    ])

    # November 26, 2026: US Thanksgiving.
    timestamp = pd.Timestamp(
        "2026-11-26 11:00",
        tz="America/New_York",
    )

    result = map_timestamp_to_session(timestamp, sessions)

    assert result == pd.Timestamp("2026-11-27")


def test_beyond_available_sessions_returns_nat():
    sessions = pd.to_datetime([
        "2026-11-30",
        "2026-12-01",
    ])

    timestamp = pd.Timestamp(
        "2026-12-02 10:00",
        tz="America/New_York",
    )

    result = map_timestamp_to_session(timestamp, sessions)

    assert pd.isna(result)


def test_daylight_saving_time_conversion():
    sessions = pd.to_datetime([
        "2026-03-09",
        "2026-03-10",
    ])

    # 15:59 EDT = 19:59 UTC.
    before_close = pd.Timestamp("2026-03-09 19:59", tz="UTC")

    # 16:00 EDT = 20:00 UTC.
    at_close = pd.Timestamp("2026-03-09 20:00", tz="UTC")

    assert map_timestamp_to_session(
        before_close, sessions
    ) == pd.Timestamp("2026-03-09")

    assert map_timestamp_to_session(
        at_close, sessions
    ) == pd.Timestamp("2026-03-10")