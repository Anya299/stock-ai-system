from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS = ROOT / "reports" / "ml" / "test_predictions.parquet"
REPORT_DIR = ROOT / "reports" / "ml"

LAG = 5

df = pd.read_parquet(PREDICTIONS)

required = {"Date", "Ticker", "target", "prediction", "baseline_prediction"}
missing = required - set(df.columns)

if missing:
    raise ValueError(f"Missing columns: {missing}")

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values(["Date", "Ticker"]).copy()

# Calculate paired squared forecast losses.
df["model_loss"] = (df["target"] - df["prediction"]) ** 2
df["baseline_loss"] = (df["target"] - df["baseline_prediction"]) ** 2

# Positive differential means Random Forest has lower squared error.
df["loss_differential"] = df["baseline_loss"] - df["model_loss"]

# Aggregate across stocks to obtain one observation per trading date.
daily = (
    df.groupby("Date")
    .agg(
        model_mse=("model_loss", "mean"),
        baseline_mse=("baseline_loss", "mean"),
        differential=("loss_differential", "mean"),
        stock_count=("Ticker", "nunique"),
    )
    .sort_index()
)

d = daily["differential"].to_numpy(dtype=float)
n = len(d)

if n <= LAG + 2:
    raise ValueError("Not enough dates for the requested HAC lag.")

# Newey-West HAC long-run variance with Bartlett weights.
centered = d - d.mean()

gamma_0 = np.dot(centered, centered) / n
long_run_variance = gamma_0

for lag in range(1, LAG + 1):
    gamma = np.dot(centered[lag:], centered[:-lag]) / n
    weight = 1 - lag / (LAG + 1)
    long_run_variance += 2 * weight * gamma

if long_run_variance <= 0:
    raise ValueError("Non-positive HAC variance; DM statistic unavailable.")

standard_error = np.sqrt(long_run_variance / n)
dm_statistic = d.mean() / standard_error

# Two-sided Student-t reference distribution.
p_value = 2 * t.sf(abs(dm_statistic), df=n - 1)

# One-sided alternative: Random Forest is more accurate.
p_value_one_sided = t.sf(dm_statistic, df=n - 1)

model_rmse = np.sqrt(daily["model_mse"].mean())
baseline_rmse = np.sqrt(daily["baseline_mse"].mean())

summary = {
    "test_dates": int(n),
    "stocks_per_date_min": int(daily["stock_count"].min()),
    "stocks_per_date_max": int(daily["stock_count"].max()),
    "hac_lag": LAG,
    "mean_daily_loss_differential": float(d.mean()),
    "dm_statistic": float(dm_statistic),
    "two_sided_p_value": float(p_value),
    "one_sided_p_value": float(p_value_one_sided),
    "model_rmse": float(model_rmse),
    "baseline_rmse": float(baseline_rmse),
    "interpretation": (
        "Random Forest has statistically significant lower squared loss "
        "at 5% (two-sided test)."
        if p_value < 0.05
        else
        "Insufficient evidence of a statistically significant difference "
        "at the 5% level."
    ),
}

daily.to_csv(REPORT_DIR / "dm_daily_loss_differentials.csv")

with open(
    REPORT_DIR / "diebold_mariano_results.json",
    "w",
    encoding="utf-8",
) as f:
    json.dump(summary, f, indent=2)

print("\n========== DIEBOLD-MARIANO TEST ==========")
print(json.dumps(summary, indent=2))
print("\nSaved:")
print(REPORT_DIR / "diebold_mariano_results.json")
print(REPORT_DIR / "dm_daily_loss_differentials.csv")
