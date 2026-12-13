import numpy as np
import pandas as pd
import pytest

from sklearn.linear_model import LinearRegression

from src.finmath import (
    simple_returns,
    log_returns,
    arithmetic_mean,
    sample_variance,
    standard_deviation,
    annualized_mean_return,
    annualized_volatility,
    covariance,
    correlation,
    beta,
    sharpe_ratio,
    sortino_ratio,
    maximum_drawdown,
    calmar_ratio,
    historical_var,
    parametric_t_var,
    historical_cvar,
    sharpe_bootstrap_ci,
    gradient_descent_linear_regression,
    plot_convergence,
)


# --------------------------------------------------
# 1. Returns
# --------------------------------------------------

def test_simple_returns_match_pandas():
    prices = pd.Series([100, 105, 102, 110, 115])
    expected = prices.pct_change(fill_method=None)
    actual = simple_returns(prices)
    pd.testing.assert_series_equal(actual, expected)


def test_log_returns_match_numpy():
    prices = np.array([100, 105, 102, 110, 115], dtype=float)
    expected = np.log(prices[1:] / prices[:-1])
    np.testing.assert_allclose(log_returns(prices), expected)


# --------------------------------------------------
# 2. Descriptive statistics
# --------------------------------------------------

def test_mean_variance_and_standard_deviation():
    returns = np.array([0.01, -0.02, 0.03, 0.015, -0.005])

    assert arithmetic_mean(returns) == pytest.approx(np.mean(returns))
    assert sample_variance(returns) == pytest.approx(np.var(returns, ddof=1))
    assert standard_deviation(returns) == pytest.approx(
        np.std(returns, ddof=1)
    )


def test_annualization():
    returns = np.array([0.01, -0.02, 0.03, 0.015, -0.005])

    assert annualized_mean_return(returns) == pytest.approx(
        np.mean(returns) * 252
    )
    assert annualized_volatility(returns) == pytest.approx(
        np.std(returns, ddof=1) * np.sqrt(252)
    )


# --------------------------------------------------
# 3. Covariance, correlation and beta
# --------------------------------------------------

def test_covariance_matches_numpy():
    x = np.array([0.01, 0.02, -0.01, 0.03, 0.015])
    y = np.array([0.02, 0.01, -0.02, 0.025, 0.01])

    assert covariance(x, y) == pytest.approx(
        np.cov(x, y, ddof=1)[0, 1]
    )


def test_correlation_matches_numpy():
    x = np.array([0.01, 0.02, -0.01, 0.03, 0.015])
    y = np.array([0.02, 0.01, -0.02, 0.025, 0.01])

    assert correlation(x, y) == pytest.approx(np.corrcoef(x, y)[0, 1])


def test_beta_matches_covariance_formula():
    asset = np.array([0.02, 0.03, -0.01, 0.04, 0.015])
    market = np.array([0.01, 0.02, -0.02, 0.03, 0.01])

    expected = np.cov(asset, market, ddof=1)[0, 1] / np.var(
        market, ddof=1
    )

    assert beta(asset, market) == pytest.approx(expected)


# --------------------------------------------------
# 4. Risk-adjusted performance
# --------------------------------------------------

def test_sharpe_ratio_matches_independent_formula():
    returns = np.array([0.01, -0.005, 0.02, 0.015, -0.002])
    daily_rf = (1 + 0.04) ** (1 / 252) - 1
    excess = returns - daily_rf

    expected = np.mean(excess) / np.std(excess, ddof=1) * np.sqrt(252)

    assert sharpe_ratio(returns, risk_free_rate=0.04) == pytest.approx(
        expected
    )


def test_sortino_ratio_is_finite():
    returns = np.array([0.01, -0.02, 0.03, -0.01, 0.015])
    result = sortino_ratio(returns)

    assert np.isfinite(result)


def test_maximum_drawdown():
    returns = np.array([0.10, -0.20, 0.10])
    expected = -0.20

    assert maximum_drawdown(returns) == pytest.approx(expected)


def test_calmar_ratio_is_finite():
    returns = np.array([0.02, -0.03, 0.04, -0.01, 0.03])

    assert np.isfinite(calmar_ratio(returns))


# --------------------------------------------------
# 5. Value at Risk and Expected Shortfall
# --------------------------------------------------

def test_historical_var():
    returns = np.array([-0.10, -0.05, -0.02, 0.01, 0.03, 0.04])

    expected = -np.quantile(returns, 0.05)

    assert historical_var(returns, 0.95) == pytest.approx(expected)


def test_student_t_var_is_positive_and_finite():
    rng = np.random.default_rng(42)
    returns = rng.standard_t(df=5, size=1000) * 0.02

    result = parametric_t_var(returns, 0.95)

    assert np.isfinite(result)
    assert result > 0


def test_historical_cvar():
    returns = np.array([-0.10, -0.05, -0.02, 0.01, 0.03, 0.04])
    cutoff = np.quantile(returns, 0.05)
    expected = -np.mean(returns[returns <= cutoff])

    assert historical_cvar(returns, 0.95) == pytest.approx(expected)


# --------------------------------------------------
# 6. Block-bootstrap Sharpe confidence interval
# --------------------------------------------------

def test_sharpe_bootstrap_is_reproducible():
    rng = np.random.default_rng(42)
    returns = rng.normal(0.0005, 0.01, 300)

    first = sharpe_bootstrap_ci(
        returns, block_length=10, n_bootstrap=100, seed=7
    )
    second = sharpe_bootstrap_ci(
        returns, block_length=10, n_bootstrap=100, seed=7
    )

    assert first["lower"] == pytest.approx(second["lower"])
    assert first["upper"] == pytest.approx(second["upper"])
    assert first["lower"] <= first["upper"]


# --------------------------------------------------
# 7. Manual gradient descent vs sklearn OLS
# --------------------------------------------------

def test_gradient_descent_matches_sklearn():
    rng = np.random.default_rng(42)

    X = rng.normal(size=(500, 3))
    true_coef = np.array([2.5, -1.2, 0.7])
    y = 4.0 + X @ true_coef + rng.normal(0, 0.05, 500)

    manual = gradient_descent_linear_regression(
        X, y, n_iterations=20000, tolerance=1e-10
    )

    reference = LinearRegression()
    reference.fit(X, y)

    np.testing.assert_allclose(
        manual.coef_, reference.coef_, rtol=1e-4, atol=1e-4
    )
    assert manual.intercept_ == pytest.approx(
        reference.intercept_, abs=1e-4
    )

    np.testing.assert_allclose(
        manual.predict(X),
        reference.predict(X),
        rtol=1e-4,
        atol=1e-4,
    )


def test_gradient_descent_loss_converges():
    rng = np.random.default_rng(10)
    X = rng.normal(size=(200, 2))
    y = 3 + 2 * X[:, 0] - X[:, 1]

    model = gradient_descent_linear_regression(X, y)

    assert model.losses_[-1] < model.losses_[0]
    assert model.n_iterations_ > 0


def test_convergence_plot_is_created(tmp_path):
    X = np.arange(20, dtype=float).reshape(-1, 1)
    y = 2 * X.reshape(-1) + 3

    model = gradient_descent_linear_regression(X, y)
    output = tmp_path / "convergence.png"

    plot_convergence(model, output)

    assert output.exists()
    assert output.stat().st_size > 0


# --------------------------------------------------
# 8. Invalid inputs and edge cases
# --------------------------------------------------

def test_covariance_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        covariance([1, 2, 3], [1, 2])


def test_beta_rejects_zero_benchmark_variance():
    with pytest.raises(ValueError):
        beta([0.01, 0.02, 0.03], [0.01, 0.01, 0.01])


def test_sharpe_rejects_zero_volatility():
    with pytest.raises(ValueError):
        sharpe_ratio([0.01, 0.01, 0.01])


def test_variance_requires_two_observations():
    with pytest.raises(ValueError):
        sample_variance([0.01])


def test_regression_rejects_mismatched_dimensions():
    with pytest.raises(ValueError):
        gradient_descent_linear_regression(
            np.array([[1], [2], [3]]),
            np.array([1, 2])
        )
