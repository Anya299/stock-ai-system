"""Financial mathematics implemented from first principles."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


TRADING_DAYS = 252


def _clean(x):
    a = np.asarray(x, dtype=float).reshape(-1)
    return a[np.isfinite(a)]


def simple_returns(prices):
    if isinstance(prices, pd.Series):
        return prices.pct_change(fill_method=None)
    p = np.asarray(prices, dtype=float)
    return p[1:] / p[:-1] - 1


def log_returns(prices):
    if isinstance(prices, pd.Series):
        return np.log(prices / prices.shift(1))
    p = np.asarray(prices, dtype=float)
    return np.log(p[1:] / p[:-1])


def arithmetic_mean(returns):
    return float(np.mean(_clean(returns)))


def sample_variance(returns):
    x = _clean(returns)
    if len(x) < 2:
        raise ValueError("At least two observations are required.")
    return float(np.var(x, ddof=1))


def standard_deviation(returns):
    return float(np.sqrt(sample_variance(returns)))


def annualized_mean_return(returns, periods=TRADING_DAYS):
    return arithmetic_mean(returns) * periods


def annualized_volatility(returns, periods=TRADING_DAYS):
    return standard_deviation(returns) * np.sqrt(periods)


def covariance(x, y):
    a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(a) != len(b):
        raise ValueError("Inputs must have equal lengths.")
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 2:
        raise ValueError("At least two paired observations are required.")
    return float(np.cov(a[mask], b[mask], ddof=1)[0, 1])


def correlation(x, y):
    a, b = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(a) != len(b):
        raise ValueError("Inputs must have equal lengths.")
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 2:
        raise ValueError("At least two paired observations are required.")
    return float(np.corrcoef(a[mask], b[mask])[0, 1])


def beta(asset_returns, benchmark_returns):
    benchmark_var = sample_variance(benchmark_returns)
    if benchmark_var == 0:
        raise ValueError("Benchmark variance cannot be zero.")
    return covariance(asset_returns, benchmark_returns) / benchmark_var


def _daily_rate(annual_rate, periods):
    return (1 + annual_rate) ** (1 / periods) - 1


def sharpe_ratio(returns, risk_free_rate=0.0, periods=TRADING_DAYS):
    x = _clean(returns)
    if len(x) < 2:
        raise ValueError("At least two observations are required.")
    daily_rf = _daily_rate(risk_free_rate, periods)
    excess = x - daily_rf
    vol = np.std(excess, ddof=1)
    if vol == 0:
        raise ValueError("Sharpe ratio is undefined for zero volatility.")
    return float(np.mean(excess) / vol * np.sqrt(periods))


def sortino_ratio(returns, target_return=0.0, periods=TRADING_DAYS):
    x = _clean(returns)
    daily_target = _daily_rate(target_return, periods)
    downside = np.minimum(x - daily_target, 0)
    downside_dev = np.sqrt(np.mean(downside ** 2))
    if downside_dev == 0:
        raise ValueError("Sortino ratio is undefined with zero downside deviation.")
    return float(np.mean(x - daily_target) * periods /
                 (downside_dev * np.sqrt(periods)))


def maximum_drawdown(returns):
    x = _clean(returns)
    if len(x) == 0:
        raise ValueError("Returns cannot be empty.")
    wealth = np.cumprod(1 + x)
    peaks = np.maximum.accumulate(np.insert(wealth, 0, 1.0))[1:]
    drawdowns = wealth / peaks - 1
    return float(np.min(drawdowns))


def calmar_ratio(returns, periods=TRADING_DAYS):
    x = _clean(returns)
    if len(x) == 0:
        raise ValueError("Returns cannot be empty.")
    wealth = np.prod(1 + x)
    if wealth <= 0:
        raise ValueError("Terminal wealth must be positive.")
    cagr = wealth ** (periods / len(x)) - 1
    mdd = abs(maximum_drawdown(x))
    if mdd == 0:
        raise ValueError("Calmar ratio is undefined with zero drawdown.")
    return float(cagr / mdd)


def historical_var(returns, confidence=0.95):
    x = _clean(returns)
    if len(x) == 0 or not 0 < confidence < 1:
        raise ValueError("Invalid observations or confidence level.")
    return float(-np.quantile(x, 1 - confidence))


def parametric_t_var(returns, confidence=0.95):
    x = _clean(returns)
    if len(x) < 3 or not 0 < confidence < 1:
        raise ValueError("At least three observations and valid confidence are required.")
    df, loc, scale = stats.t.fit(x)
    if df <= 0 or scale <= 0:
        raise ValueError("Invalid fitted Student-t distribution.")
    return float(-(loc + scale * stats.t.ppf(1 - confidence, df)))


def historical_cvar(returns, confidence=0.95):
    x = _clean(returns)
    if len(x) == 0 or not 0 < confidence < 1:
        raise ValueError("Invalid observations or confidence level.")
    cutoff = np.quantile(x, 1 - confidence)
    tail = x[x <= cutoff]
    return float(-np.mean(tail))


def sharpe_bootstrap_ci(
    returns, confidence=0.95, block_length=20,
    n_bootstrap=1000, seed=42, periods=TRADING_DAYS
):
    """Moving-block bootstrap confidence interval for annualized Sharpe."""
    x = _clean(returns)
    n = len(x)

    if n < 3 or block_length < 1 or block_length > n:
        raise ValueError("Invalid sample or block length.")

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_length))
    estimates = []

    for _ in range(n_bootstrap):
        starts = rng.integers(0, n - block_length + 1, size=n_blocks)
        sample = np.concatenate([
            x[s:s + block_length] for s in starts
        ])[:n]

        vol = np.std(sample, ddof=1)
        if vol > 0:
            estimates.append(np.mean(sample) / vol * np.sqrt(periods))

    if not estimates:
        raise ValueError("Bootstrap produced no valid Sharpe estimates.")

    alpha = 1 - confidence
    return {
        "estimate": sharpe_ratio(x, periods=periods),
        "lower": float(np.quantile(estimates, alpha / 2)),
        "upper": float(np.quantile(estimates, 1 - alpha / 2)),
        "bootstrap_estimates": np.asarray(estimates),
        "confidence": confidence,
        "block_length": block_length,
        "n_bootstrap": n_bootstrap,
    }


@dataclass
class LinearRegressionGD:
    coef_: np.ndarray
    intercept_: float
    losses_: np.ndarray
    n_iterations_: int

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return X @ self.coef_ + self.intercept_


def gradient_descent_linear_regression(
    X, y, learning_rate=None, n_iterations=10000,
    tolerance=1e-12
):
    """Batch gradient descent with internal feature scaling."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)

    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if X.ndim != 2 or len(X) != len(y):
        raise ValueError("Invalid X/y dimensions.")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("X and y must contain finite values.")

    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale[scale == 0] = 1.0
    Z = (X - mean) / scale

    design = np.column_stack([np.ones(len(Z)), Z])
    theta = np.zeros(design.shape[1])

    hessian = design.T @ design / len(y)
    max_eigenvalue = np.linalg.eigvalsh(hessian).max()
    if max_eigenvalue <= 0:
        raise ValueError("Invalid regression design matrix.")

    lr = learning_rate if learning_rate is not None else 1 / max_eigenvalue
    if lr <= 0:
        raise ValueError("Learning rate must be positive.")

    losses = []

    for _ in range(n_iterations):
        residual = design @ theta - y
        loss = float(np.mean(residual ** 2) / 2)
        losses.append(loss)

        gradient = design.T @ residual / len(y)
        theta -= lr * gradient

        if np.linalg.norm(gradient) < tolerance:
            break

    coef = theta[1:] / scale
    intercept = theta[0] - mean @ coef

    return LinearRegressionGD(
        coef_=coef,
        intercept_=float(intercept),
        losses_=np.asarray(losses),
        n_iterations_=len(losses),
    )


def plot_convergence(model, output_path):
    """Save the gradient-descent loss convergence plot."""
    import matplotlib.pyplot as plt

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(np.arange(1, len(model.losses_) + 1), model.losses_)
    ax.set(
        title="Gradient Descent Convergence",
        xlabel="Iteration",
        ylabel="Mean Squared Error / 2",
    )
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
