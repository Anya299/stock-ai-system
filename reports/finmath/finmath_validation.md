# Phase 5 ? Financial Mathematics From Scratch

## Validation status

- Dedicated financial mathematics tests: 23 passed.
- Complete project test suite: 68 passed.
- Financial mathematics module: `src/finmath.py`.

## Implemented mathematics

- Simple returns and logarithmic returns.
- Arithmetic mean, sample variance and standard deviation.
- Annualized return and volatility using 252 trading days.
- Covariance, correlation and market beta.
- Sharpe ratio and Sortino ratio.
- Maximum drawdown and Calmar ratio.
- Historical Value at Risk at 95%.
- Parametric Student-t Value at Risk at 95%.
- Historical Conditional Value at Risk / Expected Shortfall.
- Moving-block bootstrap confidence interval for Sharpe.
- Manual batch gradient-descent linear regression.
- Gradient-descent convergence visualization.

## Demonstration results

Synthetic reproducible returns were used for this demonstration.
These are not live market estimates or investment recommendations.

| Metric | Result |
|---|---:|
| Annualized Sharpe ratio | 0.071280 |
| Annualized Sortino ratio | 0.100429 |
| Maximum drawdown | -0.369923 |
| Historical VaR 95% | 0.024785 |
| Student-t VaR 95% | 0.024289 |
| Historical CVaR 95% | 0.030962 |
| Bootstrap Sharpe lower bound | -0.937342 |
| Bootstrap Sharpe upper bound | 0.971121 |

## Regression experiment

Manual gradient descent was tested against
`sklearn.linear_model.LinearRegression`.

- Iterations recorded: 15
- Initial loss: 11.3986727821
- Final loss: 0.0012714713
- Convergence chart: `gradient_descent_convergence.png`

## Verification notes

NumPy, pandas and scikit-learn were used as independent
verification references in the test suite.

PyPortfolioOpt was not installed in the project environment.
Its optional comparison has therefore not been performed.

## Methodology conventions

- Sample variance uses ddof=1.
- Annualization assumes 252 trading days.
- Risk-free and target annual rates are converted to daily
  effective rates.
- VaR and CVaR are reported as positive loss magnitudes.
- Student-t VaR uses fitted Student-t distribution parameters.
- Sharpe confidence intervals use moving-block bootstrap.
- Sortino downside deviation uses the root mean square
  of negative target-relative returns across all observations.
