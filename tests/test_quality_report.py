import pandas as pd

from src import clean


def test_sec_summary_not_run_when_files_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(clean, "PROCESSED_ROOT", tmp_path)

    result = clean.load_sec_verification_summary("test_run")

    assert result["status"] == "NOT RUN"
    assert result["events"] == 0
    assert result["checked"] == 0


def test_sec_summary_reads_available_results(tmp_path, monkeypatch):
    monkeypatch.setattr(clean, "PROCESSED_ROOT", tmp_path)

    run_dir = tmp_path / "test_run"
    run_dir.mkdir()

    events = pd.DataFrame({
        "symbol": ["AAPL", "MSFT", "AAPL"],
        "accession_number": ["a", "b", "c"],
    })

    crosscheck = pd.DataFrame({
        "earnings_match": [True, False, True, False],
    })

    events.to_parquet(run_dir / "sec_earnings_events.parquet", index=False)

    crosscheck.to_parquet(
        run_dir / "sec_outlier_earnings_crosscheck.parquet",
        index=False,
    )

    result = clean.load_sec_verification_summary("test_run")

    assert result["status"] == "PARTIAL"
    assert result["events"] == 3
    assert result["companies"] == 2
    assert result["checked"] == 4
    assert result["matched"] == 2
    assert result["unmatched"] == 2


def test_quality_report_is_generated(tmp_path, monkeypatch):
    monkeypatch.setattr(clean, "REPORT_ROOT", tmp_path)
    monkeypatch.setattr(clean, "PROCESSED_ROOT", tmp_path / "processed")

    prices = pd.DataFrame({
        "Date": pd.to_datetime(["2026-01-02", "2026-01-05"]),
        "Ticker": ["AAPL", "AAPL"],
        "Close": [100.0, 101.0],
    })

    macro = pd.DataFrame({
        "DGS10": [4.0],
        "DGS3MO": [4.2],
        "CPIAUCSL": [300.0],
        "UNRATE": [4.0],
    })

    news = pd.DataFrame({
        "id": ["news-1"],
        "ticker": ["AAPL"],
    })

    empty = pd.DataFrame()

    report_path, quality_pass = clean.generate_quality_report(
        run_id="test_run",
        rows_in=2,
        prices=prices,
        macro=macro,
        news=news,
        duplicate_prices=0,
        duplicate_news=0,
        invalid_ohlc=0,
        calendar_exceptions=empty,
        unresolved_gaps=empty,
        gaps_filled=0,
        outlier_count=0,
        sessions=pd.to_datetime(["2026-01-02", "2026-01-05"]),
    )

    assert report_path.exists()
    assert quality_pass is True

    report = report_path.read_text(encoding="utf-8")

    assert "test_run" in report
    assert "NOT RUN" in report
    assert "Price calendar coverage" in report
