from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import yaml

from scipy.optimize import minimize, linprog
from sklearn.covariance import LedoitWolf

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text())

PORT_CFG = CONFIG.get("portfolio", {})
EXP_CFG = CONFIG.get("experiment", {})

RISK_FREE_RATE = float(PORT_CFG["risk_free_rate"])
INITIAL_CAPITAL = float(PORT_CFG["initial_capital"])
REBALANCE_FREQUENCY = str(
    PORT_CFG.get("rebalance_frequency", "monthly")
).lower()

TRAIN_RATIO = float(EXP_CFG.get("train_ratio", 0.70))
VALIDATION_RATIO = float(EXP_CFG.get("validation_ratio", 0.15))
TEST_RATIO = float(EXP_CFG.get("test_ratio", 0.15))
RANDOM_STATE = int(EXP_CFG.get("random_state", 42))

MAX_WEIGHT = 0.30
TRADING_DAYS = 252
MONTE_CARLO_COUNT = 20_000
LOOKBACK = 252
TRANSACTION_COST = 0.0005
SLIPPAGE_COST = 0.0005
TOTAL_TRADING_COST = TRANSACTION_COST + SLIPPAGE_COST

DATA_PATH = ROOT / "data/processed/20261205T145030Z/clean_prices.parquet"
REGIME_PATH = ROOT / "reports/eda/regime_labels.parquet"
OUTPUT = ROOT / "reports/portfolio"

OUTPUT.mkdir(parents=True, exist_ok=True)

warnings.filterwarnings("ignore", category=RuntimeWarning)

rng = np.random.default_rng(RANDOM_STATE)


# ============================================================
# 2. LOAD AND VALIDATE DATA
# ============================================================

if REBALANCE_FREQUENCY != "monthly":
    raise ValueError(
        "This implementation currently supports monthly rebalancing only."
    )

if not np.isclose(TRAIN_RATIO + VALIDATION_RATIO + TEST_RATIO, 1.0):
    raise ValueError("Train, validation and test ratios must sum to 1.")

prices = pd.read_parquet(DATA_PATH)
prices["Date"] = pd.to_datetime(prices["Date"])

if prices.duplicated(["Date", "Ticker"]).any():
    raise ValueError("Duplicate Date-Ticker records found.")

if prices["Adj Close"].isna().any():
    raise ValueError("Missing adjusted closing prices found.")

if "is_synthetic" in prices.columns:
    if prices["is_synthetic"].fillna(True).any():
        raise ValueError("Synthetic price observations detected.")

all_tickers = sorted(prices["Ticker"].unique())
assets = [ticker for ticker in all_tickers if not ticker.startswith("^")]

if len(assets) < 4:
    raise ValueError("At least four portfolio assets are required.")

if "^GSPC" not in all_tickers:
    raise ValueError("S&P 500 benchmark ^GSPC is missing.")

price_panel = (
    prices.pivot(index="Date", columns="Ticker", values="Adj Close")
    .sort_index()
)

asset_prices = price_panel[assets].dropna()
benchmark_prices = price_panel["^GSPC"].reindex(asset_prices.index)

if benchmark_prices.isna().any():
    raise ValueError("S&P 500 prices do not align with stock dates.")

asset_returns = asset_prices.pct_change(fill_method=None).dropna()
benchmark_returns = benchmark_prices.pct_change(fill_method=None)

benchmark_returns = benchmark_returns.reindex(asset_returns.index)

if benchmark_returns.isna().any():
    raise ValueError("Missing benchmark returns.")

if not np.isfinite(asset_returns.to_numpy()).all():
    raise ValueError("Non-finite stock returns detected.")

if len(asset_returns) < LOOKBACK + 100:
    raise ValueError("Insufficient observations for the requested backtest.")

n_assets = len(assets)

if n_assets * MAX_WEIGHT < 1.0:
    raise ValueError("The maximum weight constraint is infeasible.")

print("=" * 65)
print("PHASE 9: PORTFOLIO OPTIMIZATION")
print("=" * 65)
print("Assets:", assets)
print("Number of assets:", n_assets)
print("Return observations:", len(asset_returns))
print("Date range:", asset_returns.index.min(), "to", asset_returns.index.max())
print("Risk-free rate:", RISK_FREE_RATE)
print("Maximum individual weight:", MAX_WEIGHT)
print("Initial capital:", INITIAL_CAPITAL)


# ============================================================
# 3. PORTFOLIO MATHEMATICS
# ============================================================

def annualized_return(weights, mean_daily):
    return float(np.dot(weights, mean_daily) * TRADING_DAYS)


def annualized_volatility(weights, covariance_daily):
    variance = float(weights @ covariance_daily @ weights)
    return float(np.sqrt(max(variance, 0.0) * TRADING_DAYS))


def sharpe_ratio(weights, mean_daily, covariance_daily):
    vol = annualized_volatility(weights, covariance_daily)

    if vol <= 1e-12:
        return -1e10

    expected = annualized_return(weights, mean_daily)
    return (expected - RISK_FREE_RATE) / vol


def estimate_parameters(returns):
    returns = returns.dropna()

    if len(returns) < 60:
        raise ValueError("At least 60 return observations are needed.")

    mean_daily = returns.mean().to_numpy()

    covariance_daily = LedoitWolf().fit(
        returns.to_numpy()
    ).covariance_

    covariance_daily = (
        covariance_daily + covariance_daily.T
    ) / 2

    return mean_daily, covariance_daily


BOUNDS = [(0.0, MAX_WEIGHT)] * n_assets
EQUAL_WEIGHTS = np.repeat(1.0 / n_assets, n_assets)

SUM_CONSTRAINT = {
    "type": "eq",
    "fun": lambda w: np.sum(w) - 1.0
}


def optimize_minimum_variance(mean_daily, covariance_daily):
    result = minimize(
        fun=lambda w: float(w @ covariance_daily @ w),
        x0=EQUAL_WEIGHTS.copy(),
        method="SLSQP",
        bounds=BOUNDS,
        constraints=[SUM_CONSTRAINT],
        options={"maxiter": 2000, "ftol": 1e-12}
    )

    if not result.success:
        raise RuntimeError(
            "Minimum-variance optimization failed: " + result.message
        )

    return result.x


def optimize_maximum_sharpe(mean_daily, covariance_daily, start=None):
    starts = [EQUAL_WEIGHTS.copy()]

    if start is not None:
        starts.insert(0, np.asarray(start, dtype=float))

    best = None

    for initial in starts:
        result = minimize(
            fun=lambda w: -sharpe_ratio(
                w, mean_daily, covariance_daily
            ),
            x0=initial,
            method="SLSQP",
            bounds=BOUNDS,
            constraints=[SUM_CONSTRAINT],
            options={"maxiter": 2000, "ftol": 1e-11}
        )

        if result.success:
            if best is None or result.fun < best.fun:
                best = result

    if best is None:
        raise RuntimeError("Maximum-Sharpe optimization failed.")

    return best.x


# ============================================================
# 4. INITIAL TRAINING PERIOD
# ============================================================

split_index = int(len(asset_returns) * (TRAIN_RATIO + VALIDATION_RATIO))

train_returns = asset_returns.iloc[:split_index]
test_returns = asset_returns.iloc[split_index:]

if len(test_returns) == 0:
    raise ValueError("The test period is empty.")

mean_daily, covariance_daily = estimate_parameters(train_returns)

min_variance_weights = optimize_minimum_variance(
    mean_daily, covariance_daily
)

max_sharpe_weights = optimize_maximum_sharpe(
    mean_daily, covariance_daily,
    start=min_variance_weights
)

print("\nINITIAL OPTIMIZATION")
print("Estimation observations:", len(train_returns))
print("Out-of-sample observations:", len(test_returns))
print("Out-of-sample start:", test_returns.index.min())

optimization_rows = []

for name, weights in [
    ("minimum_variance", min_variance_weights),
    ("maximum_sharpe", max_sharpe_weights),
]:
    optimization_rows.append({
        "portfolio": name,
        "expected_annual_return": annualized_return(
            weights, mean_daily
        ),
        "annualized_volatility": annualized_volatility(
            weights, covariance_daily
        ),
        "sharpe_ratio": sharpe_ratio(
            weights, mean_daily, covariance_daily
        ),
    })

pd.DataFrame(optimization_rows).to_csv(
    OUTPUT / "optimization_summary.csv", index=False
)

weights_table = pd.DataFrame({
    "Ticker": assets,
    "minimum_variance_weight": min_variance_weights,
    "maximum_sharpe_weight": max_sharpe_weights,
    "equal_weight": EQUAL_WEIGHTS,
})

weights_table.to_csv(
    OUTPUT / "optimized_weights.csv", index=False
)


# ============================================================
# 5. EFFICIENT FRONTIER
# ============================================================

max_return_result = linprog(
    c=-mean_daily,
    A_eq=np.ones((1, n_assets)),
    b_eq=[1.0],
    bounds=BOUNDS,
    method="highs"
)

if not max_return_result.success:
    raise RuntimeError("Could not calculate maximum feasible return.")

min_variance_return = annualized_return(
    min_variance_weights, mean_daily
)

maximum_feasible_return = annualized_return(
    max_return_result.x, mean_daily
)

frontier_rows = []
previous_weights = min_variance_weights.copy()

target_returns = np.linspace(
    min_variance_return,
    maximum_feasible_return,
    40
)

for target in target_returns:
    constraints = [
        SUM_CONSTRAINT,
        {
            "type": "ineq",
            "fun": lambda w, target=target: (
                np.dot(w, mean_daily) * TRADING_DAYS - target
            )
        }
    ]

    result = minimize(
        fun=lambda w: float(w @ covariance_daily @ w),
        x0=previous_weights,
        method="SLSQP",
        bounds=BOUNDS,
        constraints=constraints,
        options={"maxiter": 2000, "ftol": 1e-11}
    )

    if result.success:
        previous_weights = result.x

        frontier_rows.append({
            "target_return": target,
            "expected_annual_return": annualized_return(
                result.x, mean_daily
            ),
            "annualized_volatility": annualized_volatility(
                result.x, covariance_daily
            ),
            "sharpe_ratio": sharpe_ratio(
                result.x, mean_daily, covariance_daily
            ),
        })

frontier = pd.DataFrame(frontier_rows)

if len(frontier) < 5:
    raise RuntimeError("Insufficient successful efficient-frontier points.")

frontier.to_csv(
    OUTPUT / "efficient_frontier.csv", index=False
)


# ============================================================
# 6. MONTE CARLO: 20,000 FEASIBLE PORTFOLIOS
# ============================================================

mc_weights = []
accepted = 0

while accepted < MONTE_CARLO_COUNT:
    batch = rng.dirichlet(
        np.full(n_assets, 2.0),
        size=50_000
    )

    valid = batch[
        np.all(batch <= MAX_WEIGHT + 1e-12, axis=1)
    ]

    if len(valid):
        needed = MONTE_CARLO_COUNT - accepted
        valid = valid[:needed]
        mc_weights.append(valid)
        accepted += len(valid)

mc_weights = np.vstack(mc_weights)

mc_returns = mc_weights @ mean_daily * TRADING_DAYS

mc_variances = np.einsum(
    "ij,jk,ik->i",
    mc_weights,
    covariance_daily,
    mc_weights
)

mc_volatility = np.sqrt(
    np.maximum(mc_variances, 0) * TRADING_DAYS
)

mc_sharpe = np.divide(
    mc_returns - RISK_FREE_RATE,
    mc_volatility,
    out=np.zeros_like(mc_returns),
    where=mc_volatility > 1e-12
)

mc_table = pd.DataFrame({
    "expected_annual_return": mc_returns,
    "annualized_volatility": mc_volatility,
    "sharpe_ratio": mc_sharpe,
})

for i, ticker in enumerate(assets):
    mc_table[f"weight_{ticker}"] = mc_weights[:, i]

mc_table.to_csv(
    OUTPUT / "monte_carlo_portfolios.csv", index=False
)


# ============================================================
# 7. FRONTIER AND MONTE CARLO VISUALIZATION
# ============================================================

plt.figure(figsize=(11, 7))

plt.scatter(
    mc_volatility,
    mc_returns,
    c=mc_sharpe,
    cmap="viridis",
    s=8,
    alpha=0.35,
    label="20,000 Monte Carlo portfolios"
)

plt.plot(
    frontier["annualized_volatility"],
    frontier["expected_annual_return"],
    linewidth=2.5,
    label="Efficient frontier"
)

plt.scatter(
    annualized_volatility(max_sharpe_weights, covariance_daily),
    annualized_return(max_sharpe_weights, mean_daily),
    marker="*",
    s=220,
    label="Maximum Sharpe"
)

plt.scatter(
    annualized_volatility(min_variance_weights, covariance_daily),
    annualized_return(min_variance_weights, mean_daily),
    marker="X",
    s=110,
    label="Minimum variance"
)

plt.xlabel("Annualized volatility")
plt.ylabel("Expected annualized return")
plt.title("Efficient Frontier and Monte Carlo Portfolios")
plt.grid(alpha=0.25)
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT / "efficient_frontier.png", dpi=200)
plt.close()


# ============================================================
# 8. MONTHLY OUT-OF-SAMPLE BACKTEST
# ============================================================

def run_monthly_strategy(returns, strategy_name):
    portfolio_returns = []
    turnover_values = []
    cost_values = []

    previous_weights = None
    current_weights = None
    previous_month = None

    for date, daily_asset_returns in returns.iterrows():
        month = (date.year, date.month)

        if month != previous_month:
            if strategy_name == "equal_weight":
                new_weights = EQUAL_WEIGHTS.copy()

            elif strategy_name == "maximum_sharpe":
                history = asset_returns.loc[
                    asset_returns.index < date
                ].tail(LOOKBACK)

                if len(history) < LOOKBACK:
                    raise RuntimeError(
                        f"Insufficient historical data before {date}"
                    )

                historical_mean, historical_cov = estimate_parameters(
                    history
                )

                new_weights = optimize_maximum_sharpe(
                    historical_mean,
                    historical_cov,
                    start=current_weights
                )

            else:
                raise ValueError("Unknown strategy.")

            if current_weights is None:
                pretrade_weights = np.zeros(n_assets)
            else:
                pretrade_weights = current_weights.copy()

            turnover = 0.5 * np.abs(
                new_weights - pretrade_weights
            ).sum()

            current_weights = new_weights
            previous_month = month

        else:
            turnover = 0.0

        gross_return = float(
            np.dot(current_weights, daily_asset_returns.to_numpy())
        )

        trading_cost = turnover * TOTAL_TRADING_COST
        net_return = gross_return - trading_cost

        portfolio_returns.append(net_return)
        turnover_values.append(turnover)
        cost_values.append(trading_cost)

        denominator = 1.0 + gross_return

        if denominator <= 0:
            raise RuntimeError("Invalid portfolio value during backtest.")

        current_weights = (
            current_weights
            * (1.0 + daily_asset_returns.to_numpy())
            / denominator
        )

    return pd.DataFrame({
        strategy_name: portfolio_returns,
        f"{strategy_name}_turnover": turnover_values,
        f"{strategy_name}_cost": cost_values,
    }, index=returns.index)


optimized_backtest = run_monthly_strategy(
    test_returns, "maximum_sharpe"
)

equal_backtest = run_monthly_strategy(
    test_returns, "equal_weight"
)

backtest = optimized_backtest.join(equal_backtest)

backtest["sp500_buy_hold"] = benchmark_returns.reindex(
    backtest.index
)

if backtest.isna().any().any():
    raise ValueError("Missing values in final backtest results.")

backtest.index.name = "Date"

backtest.to_csv(
    OUTPUT / "backtest_daily_returns.csv"
)


# ============================================================
# 9. RISK AND PERFORMANCE METRICS
# ============================================================

def calculate_metrics(returns, benchmark, strategy):
    aligned = pd.concat(
        [returns.rename("strategy"), benchmark.rename("benchmark")],
        axis=1
    ).dropna()

    r = aligned["strategy"]
    b = aligned["benchmark"]

    cumulative = (1.0 + r).cumprod()

    cagr = float(
        cumulative.iloc[-1] ** (TRADING_DAYS / len(r)) - 1
    )

    annualized_mean = float(r.mean() * TRADING_DAYS)
    volatility = float(r.std(ddof=1) * np.sqrt(TRADING_DAYS))

    sharpe = (
        (annualized_mean - RISK_FREE_RATE) / volatility
        if volatility > 1e-12 else np.nan
    )

    daily_rf = (1.0 + RISK_FREE_RATE) ** (
        1.0 / TRADING_DAYS
    ) - 1.0

    downside = np.minimum(r.to_numpy() - daily_rf, 0.0)

    downside_deviation = float(
        np.sqrt(np.mean(downside ** 2) * TRADING_DAYS)
    )

    sortino = (
        (annualized_mean - RISK_FREE_RATE) / downside_deviation
        if downside_deviation > 1e-12 else np.nan
    )

    benchmark_variance = float(b.var(ddof=1))

    beta = (
        float(r.cov(b) / benchmark_variance)
        if benchmark_variance > 1e-12 else np.nan
    )

    drawdown = cumulative / cumulative.cummax() - 1.0

    return {
        "strategy": strategy,
        "observations": len(r),
        "cumulative_return": float(cumulative.iloc[-1] - 1.0),
        "CAGR": cagr,
        "annualized_arithmetic_return": annualized_mean,
        "annualized_volatility": volatility,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "beta_vs_sp500": beta,
        "maximum_drawdown": float(drawdown.min()),
    }


metrics = []

for column, label in [
    ("maximum_sharpe", "optimized_maximum_sharpe"),
    ("equal_weight", "equal_weight"),
    ("sp500_buy_hold", "sp500_buy_and_hold"),
]:
    metrics.append(
        calculate_metrics(
            backtest[column],
            backtest["sp500_buy_hold"],
            label
        )
    )

metrics_df = pd.DataFrame(metrics)

metrics_df.to_csv(
    OUTPUT / "portfolio_metrics.csv", index=False
)

comparison = metrics_df[
    ["strategy", "cumulative_return", "CAGR",
     "annualized_volatility", "sharpe_ratio",
     "sortino_ratio", "maximum_drawdown"]
].copy()

comparison.to_csv(
    OUTPUT / "portfolio_comparison.csv", index=False
)


# ============================================================
# 10. PHASE 4 MARKET REGIME PERFORMANCE
# ============================================================

if REGIME_PATH.exists():
    regimes = pd.read_parquet(REGIME_PATH)
    regimes["Date"] = pd.to_datetime(regimes["Date"])

    regime_data = (
        backtest.reset_index()
        .merge(
            regimes[["Date", "regime"]],
            on="Date",
            how="left"
        )
    )

    regime_rows = []

    for regime_name, group in regime_data.groupby(
        "regime", dropna=False
    ):
        row = {
            "regime": (
                str(regime_name)
                if pd.notna(regime_name)
                else "missing"
            ),
            "observations": len(group),
        }

        for column in [
            "maximum_sharpe",
            "equal_weight",
            "sp500_buy_hold"
        ]:
            values = group[column]
            row[f"{column}_cumulative_return"] = float(
                (1.0 + values).prod() - 1.0
            )

            row[f"{column}_mean_daily_return"] = float(
                values.mean()
            )

        regime_rows.append(row)

    pd.DataFrame(regime_rows).to_csv(
        OUTPUT / "regime_performance.csv",
        index=False
    )

else:
    print("WARNING: Phase 4 regime file not found.")


# ============================================================
# 11. EQUITY CURVE
# ============================================================

equity = INITIAL_CAPITAL * (
    1.0 + backtest[
        ["maximum_sharpe", "equal_weight", "sp500_buy_hold"]
    ]
).cumprod()

equity.to_csv(OUTPUT / "equity_curve.csv")

plt.figure(figsize=(12, 7))

for column in equity.columns:
    plt.plot(equity.index, equity[column], label=column)

plt.title("Out-of-Sample Portfolio Performance")
plt.xlabel("Date")
plt.ylabel("Portfolio value ($)")
plt.grid(alpha=0.25)
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT / "equity_curve.png", dpi=200)
plt.close()


# ============================================================
# 12. SAVE RUN SUMMARY
# ============================================================

summary = {
    "phase": 9,
    "assets": assets,
    "benchmark": "^GSPC",
    "observations": len(asset_returns),
    "training_observations": len(train_returns),
    "out_of_sample_observations": len(test_returns),
    "out_of_sample_start": str(test_returns.index.min().date()),
    "out_of_sample_end": str(test_returns.index.max().date()),
    "expected_return_method": (
        "Historical arithmetic mean of daily adjusted-price returns"
    ),
    "covariance_method": "Ledoit-Wolf shrinkage covariance",
    "risk_free_rate_annual": RISK_FREE_RATE,
    "maximum_asset_weight": MAX_WEIGHT,
    "long_only": True,
    "monte_carlo_portfolios": MONTE_CARLO_COUNT,
    "rebalancing": "Monthly",
    "transaction_cost_bps": 5,
    "slippage_bps": 5,
    "initial_capital": INITIAL_CAPITAL,
    "lookback_sessions": LOOKBACK,
    "random_state": RANDOM_STATE,
    "train_ratio": TRAIN_RATIO,
    "validation_ratio": VALIDATION_RATIO,
    "test_ratio": TEST_RATIO,
    "regime_source": str(REGIME_PATH),
    "notes": [
        "Initial optimization uses the first 85% of observations.",
        "The final 15% is reserved for out-of-sample evaluation.",
        "Monthly rebalances use only the preceding 252 trading sessions.",
        "Transaction costs and slippage are applied to one-way turnover.",
        "The S&P 500 benchmark is buy-and-hold without modeled trading costs.",
        "Historical expected returns are estimates, not forecasts."
    ]
}

(OUTPUT / "phase9_summary.json").write_text(
    json.dumps(summary, indent=2)
)


# ============================================================
# 13. FINAL REPORT
# ============================================================

print("\n" + "=" * 65)
print("PHASE 9 COMPLETED")
print("=" * 65)

print("\nOPTIMIZED WEIGHTS")
print(weights_table.to_string(index=False))

print("\nOUT-OF-SAMPLE PERFORMANCE")
print(metrics_df.round(5).to_string(index=False))

print("\nREGIME PERFORMANCE")
regime_file = OUTPUT / "regime_performance.csv"
if regime_file.exists():
    print(pd.read_csv(regime_file).round(5).to_string(index=False))

print("\nMONTE CARLO")
print("Feasible portfolios:", len(mc_table))
print("Maximum weight observed:", mc_weights.max())
print("Minimum weight observed:", mc_weights.min())

optimized_sharpe = metrics_df.loc[
    metrics_df["strategy"] == "optimized_maximum_sharpe",
    "sharpe_ratio"
].iloc[0]

equal_sharpe = metrics_df.loc[
    metrics_df["strategy"] == "equal_weight",
    "sharpe_ratio"
].iloc[0]

print("\nEXIT-GATE CHECKS")
print("Weights sum to 1:",
      np.isclose(max_sharpe_weights.sum(), 1.0))
print("Maximum weight <= 30%:",
      max_sharpe_weights.max() <= MAX_WEIGHT + 1e-8)
print("20,000 Monte Carlo portfolios:",
      len(mc_table) == MONTE_CARLO_COUNT)
print("Efficient frontier points:", len(frontier))
print("Optimized OOS Sharpe > equal-weight:",
      optimized_sharpe > equal_sharpe)

print("\nREPORT DIRECTORY:", OUTPUT)
print("Review the metrics before making any performance claims.")
