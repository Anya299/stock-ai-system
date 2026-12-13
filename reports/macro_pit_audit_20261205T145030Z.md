# Point-in-Time Macro Dataset Audit

Processed run: 20261205T145030Z
Raw macro run: 20261205T031955Z
NYSE sessions: 2999
Date range: 2015-01-02 to 2026-12-04

## Coverage

- CPIAUCSL: 2943 of 2999 sessions have values.
- UNRATE: 2955 of 2999 sessions have values.
- DGS10: 2999 of 2999 sessions have values.
- DGS3MO: 2999 of 2999 sessions have values.

## Availability methodology

- CPIAUCSL and UNRATE use FRED output_type=3 vintage history.
- Each vintage becomes available on the next NYSE session.
- Each session uses the latest available vintage for each observation.
- The latest available observation is selected; no backfill is used.
- DGS10 and DGS3MO use FRED output_type=4 initial-release-only observations.
- Treasury values become available on the next NYSE session after the FRED initial-release date.
- Treasury values are forward-carried for at most three sessions.

## Limitations

- Treasury features use initial-release-only values; later revisions are not substituted into historical features.
- Earnings coverage is partial; missing API records do not establish
  that a company had no earnings event.
- This dataset does not establish that every feature is fully
  point-in-time verified.

Output: data/processed/20261205T145030Z/macro_pit.parquet