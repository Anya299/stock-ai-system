# Phase 6 — Classical Machine Learning

## 1. Objective

Evaluate classical machine-learning models for next-observed-session
stock log-return prediction across a 12-stock universe.

## 2. Dataset

- Feature panel: 33,588 observations.
- Stocks: 12.
- Features used: 26.
- Training observations: 23,496.
- Validation observations: 5,028.
- Test observations: 5,040.
- Feature period: 2015-10-16 00:00:00 to 2026-12-03 00:00:00.

Chronological train, validation and test partitions were used.
Training labels crossing validation boundaries were purged.

## 3. Models

Models implemented in the experiment include Linear Regression,
Ridge, Lasso, Random Forest, SVR and XGBoost.

Random Forest was selected using validation MAE.

SVR and XGBoost were deferred from the final comparison because
of execution-time constraints. They must not be represented as
completed final evaluations.

## 4. Static test evaluation

| Metric | Random Forest | Zero-return baseline |
|---|---:|---:|
| MAE | 0.01483480 | 0.01493736 |
| RMSE | 0.02181637 | 0.02203666 |
| R-squared | 0.017860 | -0.002074 |
| Directional accuracy | 0.5300 | Not applicable |
| Observations | 5040 | 5040 |

## 5. Diebold-Mariano test

- Test dates: 420.
- HAC lag: 5.
- DM statistic: 1.239816.
- Two-sided p-value: 0.215737.
- One-sided p-value: 0.107869.

The two-sided p-value exceeds 0.05. Therefore, the experiment
does not establish statistically significant superiority over
the zero-return baseline.

This test evaluates the static Random Forest predictions,
not the quarterly walk-forward predictions.

## 6. Quarterly expanding-window walk-forward evaluation

- Retraining frequency: Quarterly.
- Number of quarters: 7.
- Predictions: 5040.
- Trees per refit: 50.

| Metric | Walk-forward Random Forest | Zero-return baseline |
|---|---:|---:|
| MAE | 0.01478899 | 0.01493736 |
| RMSE | 0.02175092 | 0.02203666 |
| R-squared | 0.023744 | -0.002074 |
| Directional accuracy | 0.5315 | Not applicable |

Walk-forward MAE improvement: 0.9933%.

The walk-forward experiment uses the same historical test period
as the static evaluation and is therefore a secondary analysis,
not an independent test.

## 7. Model explainability

Permutation importance was calculated on validation data using
negative mean absolute error, with three repeats.

Results are saved in:
- permutation_importance.csv
- permutation_importance_top20.csv

Native Random Forest feature importance is also available in
randomforest_feature_importance.csv.

Permutation importance measures the change in validation
prediction performance after shuffling a feature. Correlated
features can share or mask importance.

## 8. Important limitations

1. Predictive improvements over the zero-return baseline are small.
2. Statistical superiority was not established by the DM test.
3. Directional accuracy is only modestly above 50%.
4. SVR and XGBoost were deferred.
5. SHAP explanations were not performed.
6. The walk-forward model used 50 trees per refit, compared with
   150 trees in the original static model.
7. Walk-forward and static evaluations use the same test period.
8. MAPE is not a suitable primary metric for returns because
   actual returns can be zero or close to zero.
9. The DM result applies to the static model only.

## 9. Conclusion

The Random Forest model achieved modest improvements over the
zero-return baseline in both static and quarterly walk-forward
experiments. However, the Diebold-Mariano test did not establish
statistically significant superiority.

The findings support further investigation rather than a claim
of reliable stock-market predictability.

## 10. Reproducibility

Experiment scripts:
- src/models_ml.py
- src/ml_statistical_tests.py
- src/ml_walk_forward.py

Primary outputs are stored in reports/ml/ and models/ml/.
