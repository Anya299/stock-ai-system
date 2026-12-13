# Phase 4 — Exploratory Data Analysis

**Run:** `20261205T145030Z`  
**Input:** `data/processed/20261205T145030Z/clean_prices.parquet`  
**Method:** adjusted close for prices and returns; 12 equities; daily log returns.

## Dataset and scope
- Source rows: 41,986; instruments: 14; equities analyzed: 12.
- Date range: 2015-01-02 to 2026-12-04.
- Duplicate ticker/date rows after defensive deduplication: 0.
- Raw and processed source files were read only; outputs are under `reports/eda/`.

## Stationarity (ADF)
- Adjusted price-level series stationary at 5%: 0/12.
- Daily log-return series stationary at 5%: 12/12.
- Full statistics: `tables/adf_tests.csv`.
- Decision: model returns rather than assuming price levels are stationary. ADF rejection is evidence against a unit root under the test specification, not proof of stationarity.

## Return dependence
- Strongest absolute off-diagonal Pearson correlation: AMZN vs GOOGL (0.634).
- Pearson and Spearman matrices are saved separately.
- Decision: preserve cross-asset dependence in portfolio construction and evaluate diversification on rolling/out-of-sample windows.

## Volatility and VIX
- Each equity has a 21-session annualized realized-volatility plot overlaid with VIX.
- Decision: retain both VIX (market-wide stress) and realized volatility (asset-specific risk); do not treat them as interchangeable.

## Seasonality and STL
- Monthly returns are compounded from daily log returns.
- Each ticker has a month-by-year return heatmap and monthly STL decomposition.
- STL fills missing calendar months by time interpolation only for decomposition; the count is recorded in `tables/stl_summary.csv`.
- Decision: seasonality is exploratory only and must pass walk-forward out-of-sample validation before use.

## Distribution diagnostics
- Daily-return series rejecting normality at 5% by Jarque-Bera: 12/12.
- Full skewness, excess kurtosis, Jarque-Bera statistic and p-value: `tables/return_distribution_statistics.csv`.
- Decision: avoid relying on Gaussian-tail assumptions; include robust risk estimates and stress testing.

## Market regimes for later backtesting
- `regime_labels.parquet` labels each date using information available as of that date.
- Bull/bear: S&P 500 adjusted close relative to its 200-session moving average.
- High VIX: VIX above its expanding historical 80th percentile, shifted by one session.
- Regime precedence: high VIX overrides bull/bear; initial sessions without both a valid 200-session benchmark moving average and a lagged VIX threshold are `unclassified` (199 sessions in this run).
- `next_session_sp500_log_return` is an outcome column for regime analysis only; it must not be used as a feature at the same date.
- Decision: use `regime` as an as-of-date backtest segmentation field; independently test regime-conditioned strategy performance and transaction costs.

## Figure index
- `figures/price_volume/`: adjusted price, 50/200-session averages and volume per ticker.
- `figures/pearson_return_correlation.png`, `figures/spearman_return_correlation.png`.
- `figures/rolling_volatility/`: realized volatility with VIX per ticker.
- `figures/seasonality/`: month × year heatmaps per ticker.
- `figures/stl/`: STL decompositions per ticker.
- `figures/return_distributions/`: histogram, normal overlay and Q-Q plot per ticker.
- `figures/market_regimes.png`.

## Interpretation limits
- Correlation is not causation.
- ADF results depend on deterministic terms and lag selection.
- VIX is an index, not a direct forecast of each stock's realized volatility.
- Regime definitions are research labels, not guaranteed predictive states.
- This EDA is descriptive; no trading strategy is approved by these results alone.

