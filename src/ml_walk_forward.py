from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from models_ml import PREFERRED_FEATURES, metric_report

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "20261205T145030Z"
REPORTS = ROOT / "reports" / "ml"
MODELS = ROOT / "models" / "ml"

panel = pd.read_parquet(
    DATA / "features" / "feature_panel.parquet"
)

test = pd.read_parquet(
    REPORTS / "test_predictions.parquet"
)

model_path = MODELS / "randomforest_final.joblib"

if not model_path.exists():
    raise FileNotFoundError(model_path)

base_model = joblib.load(model_path)

panel["Date"] = pd.to_datetime(panel["Date"])
panel["target_date"] = pd.to_datetime(panel["target_date"])
test["Date"] = pd.to_datetime(test["Date"])
test["target_date"] = pd.to_datetime(test["target_date"])

features = PREFERRED_FEATURES

# Test predictions contain targets and predictions, not model inputs.
# Restore the original features using the unique Date + Ticker keys.
feature_columns = panel[["Date", "Ticker"] + features].copy()

if feature_columns.duplicated(["Date", "Ticker"]).any():
    raise ValueError("Feature panel contains duplicate Date/Ticker keys.")

test = test.merge(
    feature_columns,
    on=["Date", "Ticker"],
    how="left",
    validate="one_to_one",
)

missing_features = test[features].isna().sum()
missing_features = missing_features[missing_features > 0]

if not missing_features.empty:
    raise ValueError(
        "Missing features after joining test predictions:\\n"
        + missing_features.to_string()
    )

print("Successfully restored all 26 test features.")

required = features + ["Ticker", "Date", "target_date", "target"]

if not set(required).issubset(panel.columns):
    raise ValueError("Required feature or target columns are missing.")

test = test.sort_values(["Date", "Ticker"]).reset_index(drop=True)

# Use 50 trees for each quarterly retraining cycle.
# This is a deliberate runtime optimization.
template = clone(base_model)
template.set_params(
    model__n_estimators=50,
    model__n_jobs=1,
)

predictions = []
quarterly_results = []

quarters = sorted(test["Date"].dt.to_period("Q").unique())

print("\n========== QUARTERLY WALK-FORWARD ==========")
print("Quarterly windows:", len(quarters))
print("Features:", len(features))

for quarter in quarters:

    quarter_test = test.loc[
        test["Date"].dt.to_period("Q") == quarter
    ].copy()

    refit_date = quarter_test["Date"].min()

    # Only use observations whose target return was already known
    # before the first prediction date of this quarter.
    history = panel.loc[
        (panel["Date"] < refit_date)
        & (panel["target_date"] < refit_date)
    ].copy()

    if history.empty:
        raise ValueError(f"No historical training data for {quarter}.")

    model = clone(template)

    X_train = history[features + ["Ticker"]]
    y_train = history["target"].astype(float)

    X_future = quarter_test[features + ["Ticker"]]

    print(
        f"\nQuarter {quarter}: "
        f"training rows={len(history):,}, "
        f"prediction rows={len(quarter_test):,}, "
        f"refit date={refit_date.date()}"
    )

    model.fit(X_train, y_train)

    forecast = model.predict(X_future)

    quarter_test["walk_forward_prediction"] = forecast
    quarter_test["baseline_prediction"] = 0.0

    predictions.append(quarter_test)

    metrics = metric_report(
        quarter_test["target"],
        forecast,
    )

    metrics["Quarter"] = str(quarter)
    metrics["Training_rows"] = len(history)

    quarterly_results.append(metrics)

    print("Quarterly MAE:", round(metrics["MAE"], 7))

    joblib.dump(
        model,
        MODELS / f"randomforest_walkforward_{quarter}.joblib",
    )

# Combine all out-of-sample predictions.
result = pd.concat(predictions, ignore_index=True)

overall = metric_report(
    result["target"],
    result["walk_forward_prediction"],
)

baseline = metric_report(
    result["target"],
    result["baseline_prediction"],
)

result.to_parquet(
    REPORTS / "walk_forward_predictions.parquet",
    index=False,
)

pd.DataFrame(quarterly_results).to_csv(
    REPORTS / "walk_forward_quarterly_metrics.csv",
    index=False,
)

comparison = pd.DataFrame([
    {"Model": "Quarterly_WalkForward_RandomForest", **overall},
    {"Model": "ZeroReturnBaseline", **baseline},
])

comparison.to_csv(
    REPORTS / "walk_forward_leaderboard.csv",
    index=False,
)

summary = {
    "retraining_frequency": "Quarterly",
    "training_strategy": "Expanding window",
    "tree_count_per_refit": 50,
    "number_of_quarters": len(quarters),
    "number_of_predictions": len(result),
    "model_metrics": overall,
    "baseline_metrics": baseline,
    "mae_improvement_percent": (
        (baseline["MAE"] - overall["MAE"])
        / baseline["MAE"] * 100
    ),
    "leakage_control": (
        "Training observations require Date < refit date "
        "and target_date < refit date."
    ),
}

with open(
    REPORTS / "walk_forward_summary.json",
    "w",
    encoding="utf-8",
) as f:
    json.dump(summary, f, indent=2, default=str)

print("\n========== WALK-FORWARD RESULTS ==========")
print(comparison.to_string(index=False))

print("\nMAE improvement (%):", summary["mae_improvement_percent"])
print("\nReports saved in:", REPORTS)
print("Walk-forward evaluation completed.")
