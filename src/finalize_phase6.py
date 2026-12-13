from pathlib import Path
import json

import joblib
import pandas as pd
from sklearn.inspection import permutation_importance

from models_ml import PREFERRED_FEATURES, chronological_split

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "ml"
MODEL_DIR = ROOT / "models" / "ml"

DATA = (
    ROOT / "data" / "processed" / "20261205T145030Z"
    / "features" / "feature_panel.parquet"
)

print("\n========== PHASE 6 FINALIZATION ==========")

# 1. Load validation data using the original chronological split.
panel = pd.read_parquet(DATA)
train, validation, test = chronological_split(panel)

features = PREFERRED_FEATURES

X_val = validation[features + ["Ticker"]]
y_val = validation["target"].astype(float)

print("Validation rows:", len(validation))
print("Features:", len(features))

# 2. Load the validation-fitted Random Forest.
model_path = MODEL_DIR / "randomforest_validation_fitted.joblib"

if not model_path.exists():
    raise FileNotFoundError(model_path)

model = joblib.load(model_path)

# 3. Calculate permutation importance.
print("\nCalculating permutation importance...")
print("Using validation data, 3 repeats, MAE scoring.")

importance = permutation_importance(
    model,
    X_val,
    y_val,
    scoring="neg_mean_absolute_error",
    n_repeats=3,
    random_state=42,
    n_jobs=1,
)

importance_df = pd.DataFrame({
    "feature": features + ["Ticker"],
    "importance_mean": importance.importances_mean,
    "importance_std": importance.importances_std,
})

importance_df = importance_df.sort_values(
    "importance_mean",
    ascending=False,
)

importance_df.to_csv(
    REPORT / "permutation_importance.csv",
    index=False,
)

importance_df.head(20).to_csv(
    REPORT / "permutation_importance_top20.csv",
    index=False,
)

print("\nTop 10 features:")
print(importance_df.head(10).to_string(index=False))

# 4. Load experiment results.
with open(REPORT / "ml_run_summary.json", encoding="utf-8") as f:
    static = json.load(f)

with open(REPORT / "diebold_mariano_results.json", encoding="utf-8") as f:
    dm = json.load(f)

with open(REPORT / "walk_forward_summary.json", encoding="utf-8") as f:
    walk = json.load(f)

validation_leaderboard = pd.read_csv(
    REPORT / "validation_leaderboard.csv"
)

test_leaderboard = pd.read_csv(
    REPORT / "test_leaderboard.csv"
)

walk_quarters = pd.read_csv(
    REPORT / "walk_forward_quarterly_metrics.csv"
)

# 5. Verify deliverables.
required_files = [
    REPORT / "ml_run_summary.json",
    REPORT / "validation_leaderboard.csv",
    REPORT / "test_leaderboard.csv",
    REPORT / "test_predictions.parquet",
    REPORT / "randomforest_feature_importance.csv",
    REPORT / "diebold_mariano_results.json",
    REPORT / "dm_daily_loss_differentials.csv",
    REPORT / "walk_forward_predictions.parquet",
    REPORT / "walk_forward_summary.json",
    REPORT / "walk_forward_quarterly_metrics.csv",
    REPORT / "walk_forward_leaderboard.csv",
    REPORT / "permutation_importance.csv",
    REPORT / "permutation_importance_top20.csv",
]

required_models = [
    MODEL_DIR / "randomforest_validation_fitted.joblib",
    MODEL_DIR / "randomforest_final.joblib",
]

missing = [
    str(path.relative_to(ROOT))
    for path in required_files + required_models
    if not path.exists()
]

# 6. Build final research report.
test_metrics = static["test_metrics"]
baseline_metrics = static["baseline_test_metrics"]
walk_metrics = walk["model_metrics"]
walk_baseline = walk["baseline_metrics"]

report = f"""# Phase 6 — Classical Machine Learning

## 1. Objective

Evaluate classical machine-learning models for next-observed-session
stock log-return prediction across a 12-stock universe.

## 2. Dataset

- Feature panel: {len(panel):,} observations.
- Stocks: {panel["Ticker"].nunique()}.
- Features used: {len(features)}.
- Training observations: {len(train):,}.
- Validation observations: {len(validation):,}.
- Test observations: {len(test):,}.
- Feature period: {panel["Date"].min()} to {panel["Date"].max()}.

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
| MAE | {test_metrics["MAE"]:.8f} | {baseline_metrics["MAE"]:.8f} |
| RMSE | {test_metrics["RMSE"]:.8f} | {baseline_metrics["RMSE"]:.8f} |
| R-squared | {test_metrics["R2"]:.6f} | {baseline_metrics["R2"]:.6f} |
| Directional accuracy | {test_metrics["Directional_accuracy"]:.4f} | Not applicable |
| Observations | {test_metrics["Observations"]} | {baseline_metrics["Observations"]} |

## 5. Diebold-Mariano test

- Test dates: {dm["test_dates"]}.
- HAC lag: {dm["hac_lag"]}.
- DM statistic: {dm["dm_statistic"]:.6f}.
- Two-sided p-value: {dm["two_sided_p_value"]:.6f}.
- One-sided p-value: {dm["one_sided_p_value"]:.6f}.

The two-sided p-value exceeds 0.05. Therefore, the experiment
does not establish statistically significant superiority over
the zero-return baseline.

This test evaluates the static Random Forest predictions,
not the quarterly walk-forward predictions.

## 6. Quarterly expanding-window walk-forward evaluation

- Retraining frequency: Quarterly.
- Number of quarters: {walk["number_of_quarters"]}.
- Predictions: {walk["number_of_predictions"]}.
- Trees per refit: {walk["tree_count_per_refit"]}.

| Metric | Walk-forward Random Forest | Zero-return baseline |
|---|---:|---:|
| MAE | {walk_metrics["MAE"]:.8f} | {walk_baseline["MAE"]:.8f} |
| RMSE | {walk_metrics["RMSE"]:.8f} | {walk_baseline["RMSE"]:.8f} |
| R-squared | {walk_metrics["R2"]:.6f} | {walk_baseline["R2"]:.6f} |
| Directional accuracy | {walk_metrics["Directional_accuracy"]:.4f} | Not applicable |

Walk-forward MAE improvement: {walk["mae_improvement_percent"]:.4f}%.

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
"""

report_path = REPORT / "phase6_final_report.md"
report_path.write_text(report, encoding="utf-8")

# 7. Final gate.
print("\n========== PHASE 6 DELIVERABLE CHECK ==========")

for path in required_files + required_models:
    status = "PASS" if path.exists() else "MISSING"
    print(f"{status}: {path.relative_to(ROOT)}")

if missing:
    print("\nEXIT GATE: NOT PASSED")
    print("Missing artifacts:", missing)
else:
    print("\nEXIT GATE: PASSED")
    print("All required artifacts exist.")

print("\nFinal report:", report_path)
print("Permutation importance:", REPORT / "permutation_importance.csv")
print("\n========== PHASE 6 FINALIZATION COMPLETE ==========")
