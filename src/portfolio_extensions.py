from pathlib import Path
import json
import numpy as np
import pandas as pd
import yaml

from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/portfolio"
OUT.mkdir(parents=True, exist_ok=True)

CFG = yaml.safe_load((ROOT / "config.yaml").read_text())
PCFG = CFG["portfolio"]
ECFG = CFG["experiment"]

RF = float(PCFG["risk_free_rate"])
CAPITAL = float(PCFG["initial_capital"])
MAX_WEIGHT = 0.30
SECTOR_CAP = 0.40
DAYS = 252
ALPHA = 0.95
COST = 0.001

SECTORS = {
    "AAPL": "Technology",
    "MSFT": "Technology",
    "NVDA": "Technology",
    "AMZN": "Consumer Discretionary",
    "TSLA": "Consumer Discretionary",
    "CAT": "Industrials",
    "GOOGL": "Communication Services",
    "META": "Communication Services",
    "JNJ": "Healthcare",
    "JPM": "Financials",
    "WMT": "Consumer Staples",
    "XOM": "Energy",
}

prices = pd.read_parquet(
    ROOT / "data/processed/20261205T145030Z/clean_prices.parquet"
)

prices["Date"] = pd.to_datetime(prices["Date"])

panel = prices.pivot(
    index="Date", columns="Ticker", values="Adj Close"
).sort_index()

assets = sorted(SECTORS)
returns = panel[assets].pct_change(fill_method=None).dropna()

split = int(
    len(returns) *
    (float(ECFG["train_ratio"]) + float(ECFG["validation_ratio"]))
)

train = returns.iloc[:split]
test = returns.iloc[split:]

n = len(assets)
equal = np.repeat(1 / n, n)

mu = train.mean().to_numpy()
cov = LedoitWolf().fit(train.to_numpy()).covariance_
cov = (cov + cov.T) / 2

sector_indices = {
    sector: [i for i, ticker in enumerate(assets)
             if SECTORS[ticker] == sector]
    for sector in sorted(set(SECTORS.values()))
}

constraints = [
    {"type": "eq", "fun": lambda w: w.sum() - 1}
]

for sector, indices in sector_indices.items():
    constraints.append({
        "type": "ineq",
        "fun": lambda w, idx=indices: SECTOR_CAP - w[idx].sum()
    })

bounds = [(0.0, MAX_WEIGHT)] * n


def annual_vol(w):
    return float(np.sqrt(max(w @ cov @ w, 0) * DAYS))


def annual_return(w, mean=mu):
    return float(w @ mean * DAYS)


def sharpe(w, mean=mu):
    vol = annual_vol(w)
    return (annual_return(w, mean) - RF) / vol if vol > 1e-12 else -1e9


def metrics(w, name):
    r = test.to_numpy() @ w

    # Apply an initial entry-cost assumption consistently.
    r = r.copy()
    r[0] -= COST * 0.5

    equity = np.cumprod(1 + r)
    annual_mean = float(np.mean(r) * DAYS)
    vol = float(np.std(r, ddof=1) * np.sqrt(DAYS))
    daily_rf = (1 + RF) ** (1 / DAYS) - 1

    downside = np.minimum(r - daily_rf, 0)
    downside_dev = float(np.sqrt(np.mean(downside ** 2) * DAYS))

    benchmark = panel["^GSPC"].pct_change(fill_method=None)
    benchmark = benchmark.reindex(test.index).to_numpy()

    beta = (
        float(np.cov(r, benchmark, ddof=1)[0, 1] /
              np.var(benchmark, ddof=1))
        if np.var(benchmark, ddof=1) > 0 else np.nan
    )

    drawdown = equity / np.maximum.accumulate(equity) - 1

    return {
        "strategy": name,
        "test_observations": len(r),
        "cumulative_return": float(equity[-1] - 1),
        "CAGR": float(equity[-1] ** (DAYS / len(r)) - 1),
        "annualized_volatility": vol,
        "sharpe_ratio": (
            (annual_mean - RF) / vol if vol > 1e-12 else np.nan
        ),
        "sortino_ratio": (
            (annual_mean - RF) / downside_dev
            if downside_dev > 1e-12 else np.nan
        ),
        "beta_vs_sp500": beta,
        "maximum_drawdown": float(drawdown.min()),
    }


# ------------------------------------------------------------
# 1. RISK PARITY
# ------------------------------------------------------------

def risk_parity_objective(w):
    portfolio_variance = float(w @ cov @ w)
    if portfolio_variance <= 1e-15:
        return 1e9

    contributions = w * (cov @ w) / portfolio_variance
    target = np.repeat(1 / n, n)

    return float(np.sum((contributions - target) ** 2))


rp = minimize(
    risk_parity_objective,
    equal.copy(),
    method="SLSQP",
    bounds=bounds,
    constraints=constraints,
    options={"maxiter": 3000, "ftol": 1e-12}
)

if not rp.success:
    raise RuntimeError("Risk parity failed: " + rp.message)

risk_parity_weights = rp.x


# ------------------------------------------------------------

# 2. CVaR OPTIMIZATION ? FAST LINEAR PROGRAMMING

from scipy.optimize import linprog

R = train.to_numpy()
m = len(R)

# Variables: [asset weights, VaR threshold, downside slacks]
# CVaR loss = eta + mean(max(-portfolio_return - eta, 0))/(1-alpha)

objective = np.concatenate([
    np.zeros(n),
    [1.0],
    np.full(m, 1.0 / ((1 - ALPHA) * m))
])

# Slack constraint: -R*w - eta - u <= 0
A_ub = np.column_stack([
    -R,
    -np.ones(m),
    -np.eye(m)
])
b_ub = np.zeros(m)

# Sector exposure constraints
sector_rows = []
for indices in sector_indices.values():
    row = np.zeros(n + 1 + m)
    row[indices] = 1.0
    sector_rows.append(row)

if sector_rows:
    A_ub = np.vstack([
        A_ub,
        np.array(sector_rows)
    ])
    b_ub = np.concatenate([
        b_ub,
        np.full(len(sector_rows), SECTOR_CAP)
    ])

A_eq = np.zeros((1, n + 1 + m))
A_eq[0, :n] = 1.0
b_eq = np.array([1.0])

variable_bounds = (
    [(0.0, MAX_WEIGHT)] * n
    + [(None, None)]
    + [(0.0, None)] * m
)

cv = linprog(
    objective,
    A_ub=A_ub,
    b_ub=b_ub,
    A_eq=A_eq,
    b_eq=b_eq,
    bounds=variable_bounds,
    method="highs"
)

if not cv.success:
    raise RuntimeError("CVaR optimization failed: " + cv.message)

cvar_weights = cv.x[:n]

print("CVaR solver:", cv.message)
print("CVaR objective:", cv.fun)

# 3. BLACK-LITTERMAN
# ------------------------------------------------------------

# Equal-weight market-prior proxy because market capitalization
# is unavailable in the source dataset.
tau = 0.05
sigma_annual = cov * DAYS
market_weights = equal.copy()

market_return = float(mu @ market_weights * DAYS)
market_variance = float(market_weights @ sigma_annual @ market_weights)

delta = max(
    (market_return - RF) / max(market_variance, 1e-12),
    0.1
)

prior = RF + delta * sigma_annual @ market_weights

# Momentum-based relative view, calculated from training data only.
momentum = (1 + train).tail(252).prod().to_numpy() - 1

ranked = np.argsort(momentum)
bottom = ranked[:3]
top = ranked[-3:]

P = np.zeros((1, n))
P[0, top] = 1 / len(top)
P[0, bottom] = -1 / len(bottom)

Q = np.array([0.02])  # Assumed annualized relative return view.

Omega = np.array([
    [float((P @ (tau * sigma_annual) @ P.T).item()) + 1e-8]
])

middle = P @ (tau * sigma_annual) @ P.T + Omega

posterior = (
    prior
    + tau * sigma_annual @ P.T
    @ np.linalg.solve(middle, Q - P @ prior)
)

posterior_daily = posterior / DAYS

bl_result = minimize(
    lambda w: -(
        float(w @ posterior) - RF
    ) / max(annual_vol(w), 1e-12),
    equal.copy(),
    method="SLSQP",
    bounds=bounds,
    constraints=constraints,
    options={"maxiter": 3000, "ftol": 1e-11}
)

if not bl_result.success:
    raise RuntimeError("Black-Litterman optimization failed: " + bl_result.message)

bl_weights = bl_result.x


# ------------------------------------------------------------
# 4. SECTOR-CONSTRAINED MAXIMUM SHARPE COMPARISON
# ------------------------------------------------------------

ms = minimize(
    lambda w: -sharpe(w),
    equal.copy(),
    method="SLSQP",
    bounds=bounds,
    constraints=constraints,
    options={"maxiter": 3000, "ftol": 1e-11}
)

if not ms.success:
    raise RuntimeError("Sector-constrained Sharpe optimization failed.")

sector_sharpe_weights = ms.x


# ------------------------------------------------------------
# 5. WEIGHT COMPARISON
# ------------------------------------------------------------

weight_table = pd.DataFrame({
    "Ticker": assets,
    "Sector": [SECTORS[t] for t in assets],
    "Risk_Parity": risk_parity_weights,
    "CVaR": cvar_weights,
    "Black_Litterman": bl_weights,
    "Sector_Constrained_Sharpe": sector_sharpe_weights,
})

weight_table.to_csv(OUT / "advanced_weights.csv", index=False)


# ------------------------------------------------------------
# 6. PERFORMANCE COMPARISON ON THE SAME HOLDOUT
# ------------------------------------------------------------

strategies = {
    "Risk_Parity": risk_parity_weights,
    "CVaR": cvar_weights,
    "Black_Litterman": bl_weights,
    "Sector_Constrained_Sharpe": sector_sharpe_weights,
}

results = pd.DataFrame([
    metrics(w, name) for name, w in strategies.items()
])

results.to_csv(OUT / "advanced_strategy_comparison.csv", index=False)


# ------------------------------------------------------------
# 7. SECTOR EXPOSURE
# ------------------------------------------------------------

sector_rows = []

for name, w in strategies.items():
    for sector, indices in sector_indices.items():
        sector_rows.append({
            "strategy": name,
            "sector": sector,
            "weight": float(w[indices].sum())
        })

sector_table = pd.DataFrame(sector_rows)
sector_table.to_csv(OUT / "sector_exposure.csv", index=False)


# ------------------------------------------------------------
# 8. LOOKBACK ROBUSTNESS
# ------------------------------------------------------------

robustness_rows = []

for window in [252, 504, 756, 1260]:
    historical = train.tail(window)

    if len(historical) < 252:
        continue

    local_mu = historical.mean().to_numpy()
    local_cov = LedoitWolf().fit(
        historical.to_numpy()
    ).covariance_

    def local_sharpe(w):
        v = np.sqrt(max(w @ local_cov @ w * DAYS, 0))
        ret = float(w @ local_mu * DAYS)
        return (ret - RF) / v if v > 1e-12 else -1e9

    result = minimize(
        lambda w: -local_sharpe(w),
        equal.copy(),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 2000, "ftol": 1e-10}
    )

    if result.success:
        robustness_rows.append({
            "lookback_sessions": window,
            "expected_annual_return": float(
                result.x @ local_mu * DAYS
            ),
            "annualized_volatility": float(
                np.sqrt(result.x @ local_cov @ result.x * DAYS)
            ),
            "training_sharpe": local_sharpe(result.x),
            "maximum_weight": float(result.x.max()),
            "weights": json.dumps({
                assets[i]: float(result.x[i])
                for i in range(n)
            })
        })

robustness = pd.DataFrame(robustness_rows)
robustness.to_csv(OUT / "lookback_robustness.csv", index=False)


# ------------------------------------------------------------
# 9. VALIDATION AND SUMMARY
# ------------------------------------------------------------

validation = {}

for name, w in strategies.items():
    sector_max = max(
        float(w[idx].sum()) for idx in sector_indices.values()
    )

    validation[name] = {
        "weights_sum_to_one": bool(np.isclose(w.sum(), 1)),
        "asset_cap_pass": bool(w.max() <= MAX_WEIGHT + 1e-7),
        "sector_cap_pass": bool(sector_max <= SECTOR_CAP + 1e-7),
        "maximum_asset_weight": float(w.max()),
        "maximum_sector_weight": sector_max,
    }

summary = {
    "phase": 9,
    "extensions": [
        "Risk parity",
        "CVaR at 95 percent",
        "Black-Litterman with equal-weight proxy prior",
        "Sector-constrained maximum Sharpe",
        "Lookback-window robustness"
    ],
    "risk_free_rate": RF,
    "asset_cap": MAX_WEIGHT,
    "sector_cap": SECTOR_CAP,
    "black_litterman_prior": "Equal-weight proxy, not market-cap weighted",
    "black_litterman_view": (
        "Top three trailing-252-session momentum assets outperform "
        "bottom three by an assumed 2 percentage points annually."
    ),
    "cvar_confidence_level": ALPHA,
    "test_start": str(test.index.min().date()),
    "test_end": str(test.index.max().date()),
    "validation": validation
}

(OUT / "advanced_extensions_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("=" * 65)
print("PHASE 9 ADVANCED EXTENSIONS")
print("=" * 65)

print("\nADVANCED WEIGHTS")
print(weight_table.round(4).to_string(index=False))

print("\nHOLDOUT PERFORMANCE COMPARISON")
print(results.round(4).to_string(index=False))

print("\nSECTOR EXPOSURE")
print(sector_table.round(4).to_string(index=False))

print("\nLOOKBACK ROBUSTNESS")
print(robustness.drop(columns=["weights"]).round(4).to_string(index=False))

print("\nVALIDATION")
print(json.dumps(validation, indent=2))

print("\nFILES SAVED TO:", OUT)
