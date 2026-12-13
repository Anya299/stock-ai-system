from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

warnings.filterwarnings("ignore")

ROOT = Path(".")
DATA_DIR = ROOT / "data" / "processed" / "20261205T145030Z"
SENTIMENT_DIR = DATA_DIR / "sentiment"
REPORT_DIR = ROOT / "reports" / "sentiment"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

BASE_MODEL_PATH = ROOT / "models" / "ml" / "randomforest_validation_fitted.joblib"
PANEL_PATH = SENTIMENT_DIR / "feature_panel_with_sentiment.parquet"

BASE_FEATURES = [
    "log_return_1d", "log_return_5d", "log_return_10d",
    "log_return_21d", "price_to_sma_10", "price_to_sma_20",
    "price_to_sma_50", "price_to_sma_200", "rsi_14",
    "stochastic_k", "stochastic_d", "roc_10",
    "rolling_volatility_21", "atr_pct", "bollinger_width_20",
    "volume_zscore_20", "day_of_week", "month", "turn_of_month",
    "return_lag_1", "return_lag_2", "return_lag_5",
    "vix_change_1d", "sp500_log_return_1d", "CPIAUCSL", "UNRATE"
]

SENTIMENT_FEATURES = [
    "daily_sentiment",
    "sentiment_momentum_3d",
    "news_volume_spike",
    "news_count",
    "positive_share",
    "negative_share"
]

print("=" * 65)
print("PHASE 8: SENTIMENT IMPACT EVALUATION")
print("=" * 65)

# ---------------------------------------------------------
# 1. Load data and existing model
# ---------------------------------------------------------
panel = pd.read_parquet(PANEL_PATH)
base_model = joblib.load(BASE_MODEL_PATH)

panel["Date"] = pd.to_datetime(panel["Date"]).dt.normalize()
panel["target_date"] = pd.to_datetime(panel["target_date"]).dt.normalize()

required = BASE_FEATURES + SENTIMENT_FEATURES + [
    "Ticker", "Date", "target", "target_date"
]

missing = [c for c in required if c not in panel.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

# ---------------------------------------------------------
# 2. Restrict experiment to actual sentiment coverage
# ---------------------------------------------------------
sentiment_rows = panel.loc[panel["news_count"].fillna(0) > 0, "Date"]

if sentiment_rows.empty:
    raise ValueError("No sentiment-covered dates found.")

first_date = sentiment_rows.min()
last_date = sentiment_rows.max()

data = panel.loc[
    panel["Date"].between(first_date, last_date)
].copy()

# Keep exactly the same observations for both models.
data = data.dropna(subset=BASE_FEATURES + ["Ticker", "target", "target_date"])

numeric_columns = BASE_FEATURES + SENTIMENT_FEATURES
data[numeric_columns] = data[numeric_columns].replace(
    [np.inf, -np.inf], np.nan
)
data = data.dropna(subset=numeric_columns)

data = data.sort_values(["Date", "Ticker"]).reset_index(drop=True)

dates = sorted(data["Date"].unique())

if len(dates) < 6:
    raise ValueError(
        f"Only {len(dates)} usable dates. At least 6 are needed "
        "for this exploratory chronological comparison."
    )

split_index = int(len(dates) * 0.70)
split_index = min(max(split_index, 2), len(dates) - 2)
test_start = pd.Timestamp(dates[split_index])

train = data.loc[
    (data["Date"] < test_start) &
    (data["target_date"] < test_start)
].copy()

test = data.loc[data["Date"] >= test_start].copy()

if len(train) < 20 or len(test) < 10:
    raise ValueError(
        f"Insufficient rows after chronological split: "
        f"train={len(train)}, test={len(test)}"
    )

print("\nEXPERIMENT DATA")
print("Sentiment coverage:", first_date.date(), "to", last_date.date())
print("Usable sessions:", len(dates))
print("Training rows:", len(train))
print("Testing rows:", len(test))
print("Test begins:", test_start.date())

# ---------------------------------------------------------
# 3. Clone original Phase 6 model for baseline
# ---------------------------------------------------------
baseline_model = clone(base_model)

# Clone and extend the numeric feature selector for sentiment model.
sentiment_model = clone(base_model)

preprocessor = sentiment_model.named_steps["preprocessor"]
transformers = []

for name, transformer, columns in preprocessor.transformers:
    if name == "numeric":
        columns = list(columns) + SENTIMENT_FEATURES
    transformers.append((name, transformer, columns))

preprocessor.transformers = transformers

# ---------------------------------------------------------
# 4. Fit and evaluate both models on identical rows
# ---------------------------------------------------------
X_train_base = train[BASE_FEATURES + ["Ticker"]]
X_test_base = test[BASE_FEATURES + ["Ticker"]]

X_train_sent = train[BASE_FEATURES + SENTIMENT_FEATURES + ["Ticker"]]
X_test_sent = test[BASE_FEATURES + SENTIMENT_FEATURES + ["Ticker"]]

y_train = train["target"]
y_test = test["target"]

print("\nTRAINING BASELINE MODEL...")
baseline_model.fit(X_train_base, y_train)
pred_base = baseline_model.predict(X_test_base)

print("TRAINING MODEL WITH SENTIMENT...")
sentiment_model.fit(X_train_sent, y_train)
pred_sent = sentiment_model.predict(X_test_sent)

def calculate_metrics(actual, predicted):
    directional = np.mean(
        np.sign(actual.to_numpy()) == np.sign(predicted)
    )
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)),
        "Directional_Accuracy": float(directional),
        "Test_Rows": int(len(actual))
    }

baseline_metrics = calculate_metrics(y_test, pred_base)
sentiment_metrics = calculate_metrics(y_test, pred_sent)

comparison = pd.DataFrame([
    {"Model": "Baseline (without sentiment)", **baseline_metrics},
    {"Model": "Random Forest (with sentiment)", **sentiment_metrics}
])

comparison.to_csv(REPORT_DIR / "sentiment_model_comparison.csv", index=False)

mae_change = sentiment_metrics["MAE"] - baseline_metrics["MAE"]
direction_change = (
    sentiment_metrics["Directional_Accuracy"]
    - baseline_metrics["Directional_Accuracy"]
)

impact = pd.DataFrame([{
    "MAE_Without_Sentiment": baseline_metrics["MAE"],
    "MAE_With_Sentiment": sentiment_metrics["MAE"],
    "MAE_Change": mae_change,
    "MAE_Change_Percent": (
        mae_change / baseline_metrics["MAE"] * 100
        if baseline_metrics["MAE"] else np.nan
    ),
    "Directional_Accuracy_Without": baseline_metrics["Directional_Accuracy"],
    "Directional_Accuracy_With": sentiment_metrics["Directional_Accuracy"],
    "Directional_Accuracy_Change_Percentage_Points": direction_change * 100,
    "Test_Rows": len(test),
    "Test_Sessions": test["Date"].nunique()
}])

impact.to_csv(REPORT_DIR / "sentiment_impact_table.csv", index=False)

print("\nMODEL COMPARISON")
print(comparison.to_string(index=False))
print("\nSENTIMENT IMPACT")
print(impact.to_string(index=False))

# ---------------------------------------------------------
# 5. Lead-lag correlation analysis
# ---------------------------------------------------------
daily = (
    data.groupby("Date")
    .agg(
        market_sentiment=("daily_sentiment", "mean"),
        next_return=("target", "mean")
    )
    .sort_index()
)

lead_lag_rows = []

for lag in range(0, 6):
    shifted_return = daily["next_return"].shift(-lag)
    valid = pd.concat(
        [daily["market_sentiment"], shifted_return], axis=1
    ).dropna()

    correlation = (
        valid.iloc[:, 0].corr(valid.iloc[:, 1])
        if len(valid) >= 3 else np.nan
    )

    lead_lag_rows.append({
        "Sentiment_to_return_lag_sessions": lag,
        "Correlation": correlation,
        "Observations": len(valid)
    })

lead_lag = pd.DataFrame(lead_lag_rows)
lead_lag.to_csv(REPORT_DIR / "lead_lag_correlations.csv", index=False)

plt.figure(figsize=(9, 5))
plt.plot(
    lead_lag["Sentiment_to_return_lag_sessions"],
    lead_lag["Correlation"],
    marker="o"
)
plt.axhline(0, linewidth=1)
plt.title("Sentiment vs Future Return: Lead-Lag Correlation")
plt.xlabel("Trading-session lag")
plt.ylabel("Pearson correlation")
plt.xticks(range(0, 6))
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(REPORT_DIR / "lead_lag_correlation.png", dpi=160)
plt.close()

# ---------------------------------------------------------
# 6. Final machine-readable report
# ---------------------------------------------------------
report = {
    "experiment": "Phase 8 exploratory sentiment ablation",
    "sentiment_method": "VADER",
    "finbert_status": "Not run: model dependencies and weights unavailable",
    "date_start": str(first_date.date()),
    "date_end": str(last_date.date()),
    "usable_sessions": int(len(dates)),
    "train_rows": int(len(train)),
    "test_rows": int(len(test)),
    "test_start": str(test_start.date()),
    "baseline": baseline_metrics,
    "with_sentiment": sentiment_metrics,
    "mae_change": float(mae_change),
    "directional_accuracy_change_percentage_points": float(direction_change * 100),
    "interpretation": (
        "Sentiment improved both measured metrics on this exploratory "
        "holdout."
        if mae_change < 0 and direction_change > 0 else
        "Sentiment did not improve both measured metrics on this "
        "exploratory holdout."
    ),
    "limitations": [
        "News coverage is limited to a short recent period.",
        "The test set contains few trading sessions.",
        "Results are exploratory and not evidence of robust predictive value.",
        "FinBERT was not evaluated."
    ]
}

with open(REPORT_DIR / "phase8_evaluation_report.json", "w") as f:
    json.dump(report, f, indent=2)

print("\nLEAD-LAG CORRELATIONS")
print(lead_lag.to_string(index=False))

print("\nINTERPRETATION")
print(report["interpretation"])

print("\nFILES SAVED")
for name in [
    "sentiment_model_comparison.csv",
    "sentiment_impact_table.csv",
    "lead_lag_correlations.csv",
    "lead_lag_correlation.png",
    "phase8_evaluation_report.json"
]:
    print(REPORT_DIR / name)

print("\nPHASE 8 EVALUATION SCRIPT COMPLETED.")
