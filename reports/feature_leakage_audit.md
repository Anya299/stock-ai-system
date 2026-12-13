# Feature Leakage and Point-in-Time Audit

## Prediction convention
Predictions are assumed to be generated after the trading session closes and target the next observed trading session.

## Verified controls
- Technical indicators use current-session and historical observations.
- Historical return lags use positive shifts only.
- The next-session target and target date are kept outside the feature registry.
- Chronological train, validation and test partitions are used.
- Training labels crossing validation/test boundaries are purged.
- Imputers and scalers are fitted on training rows only.
- CPI and unemployment use FRED vintage history, with vintages becoming available from the next NYSE session.
- News publication timestamps are converted from UTC to New York time before session mapping.
- After-close, weekend and holiday news is assigned to the next available trading session.
- S&P 500 and VIX features use same-session values under the after-market-close prediction convention.

## Known limitations
- Treasury historical revisions are not reconstructed. Treasury values may reflect later revisions.
- This audit does not establish that every upstream data source is fully point-in-time verified.
- News mapping uses a 16:00 ET cutoff; the convention should be revisited if the prediction timestamp changes.
- The audit is based on source-code inspection, not a formal exhaustive leakage test.

## Conclusion
The inspected feature pipeline has strong chronological and point-in-time controls for next-session prediction after market close. The pipeline receives a conditional pass, not a claim of complete leakage elimination.
