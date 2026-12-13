"""
Phase 4 — Exploratory Data Analysis for stock-ai-system.

Reads the existing cleaned prices only. It does not download data or modify
raw/processed source files. All EDA outputs are written under reports/eda/.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.seasonal import STL

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_ID = "20261205T145030Z"
EQUITY_TICKERS = [
    "AAPL", "AMZN", "CAT", "GOOGL", "JNJ", "JPM",
    "META", "MSFT", "NVDA", "TSLA", "WMT", "XOM",
]
BENCHMARK = "^GSPC"
VIX = "^VIX"


def save_figure(fig, path: Path, caption: str) -> None:
    """Add a decision-linked caption and save a readable figure."""
    fig.text(
        0.01, 0.012, caption, ha="left", va="bottom",
        fontsize=8, wrap=True,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.9},
    )
    fig.tight_layout(rect=(0, 0.075, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def adf_result(series: pd.Series, label: str) -> dict:
    clean = pd.Series(series).replace([np.inf, -np.inf], np.nan).dropna()
    if len(clean) < 30 or clean.nunique() < 2:
        return {
            "series": label, "n": len(clean), "adf_statistic": np.nan,
            "p_value": np.nan, "used_lags": np.nan, "critical_5pct": np.nan,
            "stationary_5pct": False, "status": "insufficient_or_constant_data",
        }
    result = adfuller(clean, regression="c", autolag="AIC", result_object=False)
    return {
        "series": label, "n": len(clean), "adf_statistic": result[0],
        "p_value": result[1], "used_lags": result[2],
        "critical_5pct": result[4]["5%"],
        "stationary_5pct": bool(result[1] < 0.05),
        "status": "ok",
    }


def main(run_id: str) -> None:
    input_path = ROOT / "data" / "processed" / run_id / "clean_prices.parquet"
    if not input_path.exists():
        raise FileNotFoundError(f"Required cleaned price file not found: {input_path}")

    out = ROOT / "reports" / "eda"
    figures = out / "figures"
    tables = out / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)

    raw = pd.read_parquet(input_path)
    required = {"Date", "Ticker", "Adj Close", "Volume"}
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(f"clean_prices.parquet missing required columns: {sorted(missing)}")

    raw["Date"] = pd.to_datetime(raw["Date"]).dt.tz_localize(None)
    raw = raw.sort_values(["Ticker", "Date"]).drop_duplicates(["Ticker", "Date"])
    raw["Adj Close"] = pd.to_numeric(raw["Adj Close"], errors="coerce")
    raw["Volume"] = pd.to_numeric(raw["Volume"], errors="coerce")

    available = set(raw["Ticker"].dropna().unique())
    missing_tickers = set(EQUITY_TICKERS + [BENCHMARK, VIX]) - available
    if missing_tickers:
        raise ValueError(f"Required tickers missing from cleaned prices: {sorted(missing_tickers)}")

    price = raw.pivot(index="Date", columns="Ticker", values="Adj Close").sort_index()
    volume = raw.pivot(index="Date", columns="Ticker", values="Volume").sort_index()
    log_returns = np.log(price / price.shift(1))
    equity_prices = price[EQUITY_TICKERS]
    equity_returns = log_returns[EQUITY_TICKERS]

    # Dataset inventory
    inventory = {
        "run_id": run_id,
        "source_file": str(input_path.relative_to(ROOT)),
        "source_rows": int(len(raw)),
        "date_min": str(raw["Date"].min().date()),
        "date_max": str(raw["Date"].max().date()),
        "tickers": sorted(raw["Ticker"].unique().tolist()),
        "equity_tickers": EQUITY_TICKERS,
        "duplicate_ticker_dates_after_dedup": int(raw.duplicated(["Ticker", "Date"]).sum()),
        "missing_adjusted_close_by_ticker": price.isna().sum().to_dict(),
        "note": "Adjusted close is used for return and moving-average analysis.",
    }
    (out / "dataset_inventory.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")

    # 1. Adjusted-price trend and volume per equity.
    for ticker in EQUITY_TICKERS:
        s = equity_prices[ticker].dropna()
        v = volume[ticker].reindex(s.index)
        ma50 = s.rolling(50, min_periods=50).mean()
        ma200 = s.rolling(200, min_periods=200).mean()
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(12, 7), sharex=True,
            gridspec_kw={"height_ratios": [3, 1]},
        )
        ax1.plot(s.index, s, label="Adjusted close", linewidth=1)
        ax1.plot(ma50.index, ma50, label="50-session MA", linewidth=1)
        ax1.plot(ma200.index, ma200, label="200-session MA", linewidth=1)
        ax1.set_title(f"{ticker}: adjusted price and moving averages")
        ax1.set_ylabel("Adjusted price")
        ax1.legend(loc="upper left")
        ax1.grid(alpha=0.2)
        ax2.bar(v.index, v.values, width=1.0)
        ax2.set_ylabel("Volume")
        ax2.set_xlabel("Date")
        ax2.grid(alpha=0.2)
        last = s.index[-1]
        trend = "above" if pd.notna(ma200.loc[last]) and s.loc[last] > ma200.loc[last] else "at/below"
        caption = (
            f"Finding: latest adjusted close is {trend} its 200-session average "
            f"({s.iloc[-1]:.2f} vs {ma200.loc[last]:.2f}). "
            "Decision: retain both trend and volume context; do not use a moving-average "
            "crossover as a standalone trade signal."
        )
        save_figure(fig, figures / "price_volume" / f"{ticker}_price_volume.png", caption)

    # 2. ADF tests: price levels and daily log returns.
    adf_rows = []
    for ticker in EQUITY_TICKERS:
        adf_rows.append(adf_result(equity_prices[ticker], f"{ticker}_adjusted_price_level"))
        adf_rows.append(adf_result(equity_returns[ticker], f"{ticker}_daily_log_return"))
    adf_df = pd.DataFrame(adf_rows)
    adf_df.to_csv(tables / "adf_tests.csv", index=False)

    # 3. Pearson and Spearman correlation of equity daily log returns.
    pearson = equity_returns.corr(method="pearson")
    spearman = equity_returns.corr(method="spearman")
    pearson.to_csv(tables / "pearson_return_correlations.csv")
    spearman.to_csv(tables / "spearman_return_correlations.csv")

    for method, matrix in [("Pearson", pearson), ("Spearman", spearman)]:
        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(matrix.values, vmin=-1, vmax=1, cmap="coolwarm", aspect="auto")
        ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=45, ha="right")
        ax.set_yticks(range(len(matrix.index)), matrix.index)
        ax.set_title(f"{method} correlation: daily equity log returns")
        fig.colorbar(im, ax=ax, label="Correlation")
        vals = matrix.where(~np.eye(len(matrix), dtype=bool)).stack()
        if len(vals):
            pair = vals.abs().idxmax()
            strongest = float(matrix.loc[pair[0], pair[1]])
            caption = (
                f"Finding: strongest absolute off-diagonal {method.lower()} correlation "
                f"is {pair[0]} vs {pair[1]} ({strongest:.2f}). "
                "Decision: account for cross-asset dependence in portfolio sizing and "
                "diversification; correlations are descriptive, not causal."
            )
        else:
            caption = "Finding: insufficient pairwise return data. Decision: do not infer diversification."
        save_figure(fig, figures / f"{method.lower()}_return_correlation.png", caption)

    # 4. 21-session annualized realized volatility with VIX overlay, one figure per equity.
    vix_level = price[VIX]
    for ticker in EQUITY_TICKERS:
        realized = equity_returns[ticker].rolling(21, min_periods=21).std() * np.sqrt(252) * 100
        aligned_vix = vix_level.reindex(realized.index)
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(realized.index, realized, label=f"{ticker} 21-session realized vol (annualized %)")
        ax.set_ylabel("Realized volatility (%)")
        ax.set_title(f"{ticker}: realized volatility vs VIX")
        ax.grid(alpha=0.2)
        ax2 = ax.twinx()
        ax2.plot(aligned_vix.index, aligned_vix, label="VIX", alpha=0.75, linewidth=0.9)
        ax2.set_ylabel("VIX index")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper left")
        corr = pd.concat([realized.rename("realized"), aligned_vix.rename("vix")], axis=1).corr().iloc[0, 1]
        caption = (
            f"Finding: correlation between 21-session realized volatility and VIX is "
            f"{corr:.2f} over overlapping observations. "
            "Decision: use VIX as a market stress/regime input, while retaining "
            "asset-specific realized volatility as a separate risk measure."
        )
        save_figure(fig, figures / "rolling_volatility" / f"{ticker}_volatility_vix.png", caption)

    # 5. Month x year seasonal heatmaps of compounded monthly returns.
    monthly_returns = np.expm1(equity_returns.resample("ME").sum(min_count=1))
    monthly_returns.to_csv(tables / "monthly_compounded_returns.csv")
    for ticker in EQUITY_TICKERS:
        s = monthly_returns[ticker].dropna()
        frame = s.to_frame("return")
        frame["year"] = frame.index.year
        frame["month"] = frame.index.month
        pivot = frame.pivot(index="month", columns="year", values="return") * 100
        fig, ax = plt.subplots(figsize=(13, 5))
        data = pivot.values
        finite = data[np.isfinite(data)]
        limit = max(1.0, float(np.nanpercentile(np.abs(finite), 95))) if len(finite) else 1.0
        im = ax.imshow(data, aspect="auto", cmap="RdYlGn", vmin=-limit, vmax=limit)
        ax.set_yticks(range(12), ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                                  "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
        ax.set_xticks(range(len(pivot.columns)), pivot.columns, rotation=45)
        ax.set_title(f"{ticker}: monthly compounded return seasonality (%)")
        fig.colorbar(im, ax=ax, label="Monthly return (%)")
        avg_month = s.groupby(s.index.month).mean()
        best_month = int(avg_month.idxmax()) if len(avg_month) else None
        worst_month = int(avg_month.idxmin()) if len(avg_month) else None
        caption = (
            f"Finding: historical average monthly return is highest in month {best_month} "
            f"and lowest in month {worst_month}; sample effects and regime changes may dominate. "
            "Decision: treat calendar seasonality as a diagnostic only; do not hard-code "
            "a month-based strategy without out-of-sample validation."
        )
        save_figure(fig, figures / "seasonality" / f"{ticker}_month_year_heatmap.png", caption)

    # 6. STL decomposition of monthly compounded returns.
    stl_rows = []
    for ticker in EQUITY_TICKERS:
        s = monthly_returns[ticker].dropna()
        if len(s) < 36:
            stl_rows.append({"ticker": ticker, "status": "insufficient_months", "n_months": len(s)})
            continue
        # Complete calendar-month index; missing months remain missing then are interpolated
        # only for decomposition, with this choice explicitly recorded.
        full_index = pd.date_range(s.index.min().to_period("M").to_timestamp(),
                                   s.index.max().to_period("M").to_timestamp(), freq="MS")
        monthly = s.copy()
        monthly.index = monthly.index.to_period("M").to_timestamp()
        monthly = monthly.reindex(full_index)
        missing_months = int(monthly.isna().sum())
        monthly_for_stl = monthly.interpolate(method="time", limit_direction="both")
        result = STL(monthly_for_stl, period=12, robust=True).fit()
        fig = result.plot()
        fig.set_size_inches(12, 8)
        fig.suptitle(f"{ticker}: STL decomposition of monthly compounded returns", y=1.01)
        seasonal_sd = float(result.seasonal.std())
        resid_sd = float(result.resid.std())
        stl_rows.append({
            "ticker": ticker, "status": "ok", "n_months": len(monthly_for_stl),
            "interpolated_missing_months": missing_months,
            "seasonal_std": seasonal_sd, "residual_std": resid_sd,
            "seasonal_to_residual_std_ratio": seasonal_sd / resid_sd if resid_sd else np.nan,
        })
        caption = (
            f"Finding: seasonal component standard deviation is {seasonal_sd:.4f}; "
            f"residual standard deviation is {resid_sd:.4f}. "
            f"{missing_months} missing calendar months were interpolated for decomposition. "
            "Decision: use STL as descriptive evidence only; seasonal structure must survive "
            "walk-forward testing before it can affect portfolio rules."
        )
        save_figure(fig, figures / "stl" / f"{ticker}_stl.png", caption)
    pd.DataFrame(stl_rows).to_csv(tables / "stl_summary.csv", index=False)

    # 7. Return distributions, normal overlays, QQ plots, skewness, kurtosis and JB.
    dist_rows = []
    for ticker in EQUITY_TICKERS:
        s = equity_returns[ticker].replace([np.inf, -np.inf], np.nan).dropna()
        if len(s) < 30:
            dist_rows.append({"ticker": ticker, "n": len(s), "status": "insufficient_data"})
            continue
        skew = float(stats.skew(s, bias=False))
        excess_kurtosis = float(stats.kurtosis(s, fisher=True, bias=False))
        jb_stat, jb_p = stats.jarque_bera(s)
        mu, sigma = float(s.mean()), float(s.std(ddof=1))
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        ax1.hist(s, bins=60, density=True, alpha=0.7, label="Observed returns")
        x = np.linspace(float(s.min()), float(s.max()), 400)
        ax1.plot(x, stats.norm.pdf(x, mu, sigma), label="Normal with sample mean/std")
        ax1.set_title(f"{ticker}: daily log-return distribution")
        ax1.set_xlabel("Daily log return")
        ax1.set_ylabel("Density")
        ax1.legend()
        stats.probplot(s, dist="norm", plot=ax2)
        ax2.set_title("Normal Q-Q plot")
        fig.suptitle(f"{ticker}: distribution diagnostics")
        dist_rows.append({
            "ticker": ticker, "n": len(s), "mean": mu, "std": sigma,
            "skewness": skew, "excess_kurtosis": excess_kurtosis,
            "jarque_bera_statistic": float(jb_stat), "jarque_bera_p_value": float(jb_p),
            "reject_normality_5pct": bool(jb_p < 0.05),
        })
        caption = (
            f"Finding: skew={skew:.3f}, excess kurtosis={excess_kurtosis:.3f}, "
            f"Jarque-Bera p={jb_p:.3g}. "
            f"{'Normality is rejected at 5%.' if jb_p < 0.05 else 'Normality is not rejected at 5%.'} "
            "Decision: do not assume Gaussian tails; use robust risk estimates and stress tests."
        )
        save_figure(fig, figures / "return_distributions" / f"{ticker}_returns_distribution_qq.png", caption)
    dist_df = pd.DataFrame(dist_rows)
    dist_df.to_csv(tables / "return_distribution_statistics.csv", index=False)

    # 8. Point-in-time market regime labels. High-VIX threshold uses only prior observations.
    benchmark_close = price[BENCHMARK]
    benchmark_sma200 = benchmark_close.rolling(200, min_periods=200).mean()
    vix_threshold = vix_level.expanding(min_periods=60).quantile(0.80).shift(1)
    regime = pd.Series("unclassified", index=price.index, dtype="object")
    valid_regime = (
        benchmark_sma200.notna()
        & vix_threshold.notna()
        & vix_level.notna()
    )
    regime.loc[valid_regime] = np.where(
        vix_level.loc[valid_regime] > vix_threshold.loc[valid_regime],
        "high_vix",
        np.where(
            benchmark_close.loc[valid_regime] >= benchmark_sma200.loc[valid_regime],
            "bull",
            "bear",
        ),
    )
    regime_df = pd.DataFrame({
        "Date": price.index,
        "sp500_adj_close": benchmark_close.values,
        "sp500_sma200": benchmark_sma200.values,
        "vix": vix_level.values,
        "vix_expanding_p80_lagged": vix_threshold.values,
        "regime": regime.values,
        "next_session_sp500_log_return": log_returns[BENCHMARK].shift(-1).values,
    })
    regime_df.to_parquet(out / "regime_labels.parquet", index=False)
    regime_summary = (
        regime_df.groupby("regime", dropna=False)
        .agg(sessions=("Date", "size"),
             mean_next_session_return=("next_session_sp500_log_return", "mean"),
             volatility_next_session_return=("next_session_sp500_log_return", "std"))
        .reset_index()
    )
    regime_summary["session_share"] = regime_summary["sessions"] / regime_summary["sessions"].sum()
    regime_summary.to_csv(tables / "regime_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(12, 5))
    for label in ["bull", "bear", "high_vix", "unclassified"]:
        subset = regime_df[regime_df["regime"] == label]
        if not subset.empty:
            ax.scatter(subset["Date"], subset["sp500_adj_close"], s=5, label=label)
    ax.plot(regime_df["Date"], regime_df["sp500_sma200"], linewidth=0.8, label="S&P 500 200-session MA")
    ax.set_title("Point-in-time market regime labels")
    ax.set_ylabel("S&P 500 adjusted close")
    ax.set_xlabel("Date")
    ax.legend(markerscale=3, ncol=3)
    ax.grid(alpha=0.2)
    counts = regime_df["regime"].value_counts(normalize=True).mul(100).round(1).to_dict()
    caption = (
        f"Finding: regime session shares (%): {counts}. Bull/bear uses the S&P 500 close "
        "against its 200-session average; high-VIX uses an expanding 80th percentile "
        "threshold lagged by one session. Decision: carry these labels into backtesting "
        "as-of each session; never recompute thresholds using future observations."
    )
    save_figure(fig, figures / "market_regimes.png", caption)

    # 9. Compact, decision-linked findings report.
    adf_prices = adf_df[adf_df["series"].str.endswith("_adjusted_price_level")]
    adf_returns = adf_df[adf_df["series"].str.endswith("_daily_log_return")]
    stationary_price_count = int(adf_prices["stationary_5pct"].sum())
    stationary_return_count = int(adf_returns["stationary_5pct"].sum())
    nonnormal_count = int(dist_df.get("reject_normality_5pct", pd.Series(dtype=bool)).sum())
    top_corr = pearson.where(~np.eye(len(pearson), dtype=bool)).stack()
    top_pair = top_corr.abs().idxmax() if len(top_corr) else ("n/a", "n/a")
    report = f"""# Phase 4 — Exploratory Data Analysis

**Run:** `{run_id}`  
**Input:** `data/processed/{run_id}/clean_prices.parquet`  
**Method:** adjusted close for prices and returns; 12 equities; daily log returns.

## Dataset and scope
- Source rows: {len(raw):,}; instruments: {len(available)}; equities analyzed: {len(EQUITY_TICKERS)}.
- Date range: {raw['Date'].min().date()} to {raw['Date'].max().date()}.
- Duplicate ticker/date rows after defensive deduplication: {raw.duplicated(['Ticker', 'Date']).sum()}.
- Raw and processed source files were read only; outputs are under `reports/eda/`.

## Stationarity (ADF)
- Adjusted price-level series stationary at 5%: {stationary_price_count}/{len(adf_prices)}.
- Daily log-return series stationary at 5%: {stationary_return_count}/{len(adf_returns)}.
- Full statistics: `tables/adf_tests.csv`.
- Decision: model returns rather than assuming price levels are stationary. ADF rejection is evidence against a unit root under the test specification, not proof of stationarity.

## Return dependence
- Strongest absolute off-diagonal Pearson correlation: {top_pair[0]} vs {top_pair[1]} ({pearson.loc[top_pair[0], top_pair[1]]:.3f}).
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
- Daily-return series rejecting normality at 5% by Jarque-Bera: {nonnormal_count}/{len(dist_df)}.
- Full skewness, excess kurtosis, Jarque-Bera statistic and p-value: `tables/return_distribution_statistics.csv`.
- Decision: avoid relying on Gaussian-tail assumptions; include robust risk estimates and stress testing.

## Market regimes for later backtesting
- `regime_labels.parquet` labels each date using information available as of that date.
- Bull/bear: S&P 500 adjusted close relative to its 200-session moving average.
- High VIX: VIX above its expanding historical 80th percentile, shifted by one session.
- Regime precedence: high VIX overrides bull/bear; first 60 sessions without a lagged threshold are `unclassified`.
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
"""
    (out / "findings.md").write_text(report, encoding="utf-8")

    print("\nPHASE 4 EDA COMPLETE")
    print(f"Input: {input_path}")
    print(f"Output: {out}")
    print(f"Figures: {sum(1 for _ in figures.rglob('*.png'))}")
    print(f"Tables: {sum(1 for _ in tables.iterdir() if _.is_file())}")
    print(f"Regime labels: {out / 'regime_labels.parquet'}")
    print(f"Findings report: {out / 'findings.md'}")
    print("\nRead findings.md and inspect captions before declaring the EDA exit gate passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID)
    args = parser.parse_args()
    main(args.run_id)
