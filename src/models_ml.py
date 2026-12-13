from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import LinearSVR
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed" / "20261205T145030Z"
FEATURE_DIR = DATA_DIR / "features"

MODEL_DIR = ROOT / "models" / "ml"
REPORT_DIR = ROOT / "reports" / "ml"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_SPLITS = 5

# Primary feature set: stationary or normalized features,
# plus macro variables with point-in-time treatment.
PREFERRED_FEATURES = [
    "log_return_1d",
    "log_return_5d",
    "log_return_10d",
    "log_return_21d",
    "price_to_sma_10",
    "price_to_sma_20",
    "price_to_sma_50",
    "price_to_sma_200",
    "rsi_14",
    "stochastic_k",
    "stochastic_d",
    "roc_10",
    "rolling_volatility_21",
    "atr_pct",
    "bollinger_width_20",
    "volume_zscore_20",
    "day_of_week",
    "month",
    "turn_of_month",
    "return_lag_1",
    "return_lag_2",
    "return_lag_5",
    "vix_change_1d",
    "sp500_log_return_1d",
    "CPIAUCSL",
    "UNRATE",
]

TARGET = "target"
DATE = "Date"
TARGET_DATE = "target_date"
TICKER = "Ticker"


def load_data():
    panel_path = FEATURE_DIR / "feature_panel.parquet"
    registry_path = FEATURE_DIR / "feature_registry.csv"

    if not panel_path.exists():
        raise FileNotFoundError(panel_path)

    if not registry_path.exists():
        raise FileNotFoundError(registry_path)

    panel = pd.read_parquet(panel_path)
    registry = pd.read_csv(registry_path)

    required = {DATE, TARGET_DATE, TICKER, TARGET}
    missing = required - set(panel.columns)

    if missing:
        raise ValueError(f"Missing required panel columns: {sorted(missing)}")

    registered = set(registry["name"].astype(str))
    selected = [
        name for name in PREFERRED_FEATURES
        if name in registered and name in panel.columns
    ]

    missing_features = sorted(set(PREFERRED_FEATURES) - set(selected))

    if missing_features:
        raise ValueError(
            "Expected primary features missing from registry/panel: "
            + ", ".join(missing_features)
        )

    # Ensure the duplicated lag is not accidentally included.
    if "target_lag_1" in selected:
        raise AssertionError("Duplicate target_lag_1 must not be used.")

    panel[DATE] = pd.to_datetime(panel[DATE])
    panel[TARGET_DATE] = pd.to_datetime(panel[TARGET_DATE])

    panel = panel.sort_values([DATE, TICKER]).reset_index(drop=True)

    if panel.duplicated([DATE, TICKER]).any():
        raise ValueError("Duplicate ticker/date observations detected.")

    if panel[TARGET].isna().any():
        raise ValueError("Missing target values detected.")

    if panel[TARGET_DATE].isna().any():
        raise ValueError("Missing target dates detected.")

    if panel["is_synthetic"].astype(bool).any():
        raise ValueError("Synthetic observations found in modeling data.")

    return panel, selected


def chronological_split(panel, train_ratio=0.70, val_ratio=0.15):
    dates = np.array(sorted(panel[DATE].unique()))

    train_end = int(len(dates) * train_ratio)
    val_end = int(len(dates) * (train_ratio + val_ratio))

    val_start = pd.Timestamp(dates[train_end])
    test_start = pd.Timestamp(dates[val_end])

    train = panel.loc[panel[DATE] < val_start].copy()
    val = panel.loc[
        (panel[DATE] >= val_start) & (panel[DATE] < test_start)
    ].copy()
    test = panel.loc[panel[DATE] >= test_start].copy()

    # Purge labels whose outcome date crosses the next split boundary.
    train = train.loc[train[TARGET_DATE] < val_start].copy()
    val = val.loc[val[TARGET_DATE] < test_start].copy()
    test = test.loc[test[TARGET_DATE].notna()].copy()

    if train[TARGET_DATE].max() >= val[DATE].min():
        raise AssertionError("Training labels overlap validation dates.")

    if val[TARGET_DATE].max() >= test[DATE].min():
        raise AssertionError("Validation labels overlap test dates.")

    return train, val, test


def build_preprocessor(numeric_features, scale_numeric):
    numeric_steps = [
        ("imputer", SimpleImputer(strategy="median")),
    ]

    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(numeric_steps)

    ticker_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("ticker", ticker_pipeline, [TICKER]),
    ])


def make_date_cv(frame):
    """
    TimeSeriesSplit on unique dates.
    All tickers for a date stay in the same fold.
    Purge training labels that reach the validation period.
    """
    unique_dates = np.array(sorted(frame[DATE].unique()))
    splitter = TimeSeriesSplit(n_splits=N_SPLITS)

    splits = []

    for train_date_idx, val_date_idx in splitter.split(unique_dates):
        train_dates = unique_dates[train_date_idx]
        val_dates = unique_dates[val_date_idx]

        val_start = pd.Timestamp(val_dates[0])

        train_mask = (
            frame[DATE].isin(train_dates)
            & (frame[TARGET_DATE] < val_start)
        )
        val_mask = frame[DATE].isin(val_dates)

        train_idx = np.flatnonzero(train_mask.to_numpy())
        val_idx = np.flatnonzero(val_mask.to_numpy())

        if len(train_idx) == 0 or len(val_idx) == 0:
            raise ValueError("Empty chronological CV fold.")

        if frame.iloc[train_idx][TARGET_DATE].max() >= val_start:
            raise AssertionError("CV fold has target leakage.")

        splits.append((train_idx, val_idx))

    return splits


def make_pipeline(model, numeric_features, scale_numeric):
    return Pipeline([
        (
            "preprocessor",
            build_preprocessor(numeric_features, scale_numeric),
        ),
        ("model", model),
    ])


def metric_report(y_true, predictions):
    y_true = np.asarray(y_true, dtype=float)
    predictions = np.asarray(predictions, dtype=float)

    errors = y_true - predictions
    valid_mape = np.abs(y_true) > 1e-8

    predicted_direction = np.sign(predictions)
    actual_direction = np.sign(y_true)

    directional_mask = predicted_direction != 0

    directional_accuracy = (
        float(np.mean(
            predicted_direction[directional_mask]
            == actual_direction[directional_mask]
        ))
        if directional_mask.any()
        else np.nan
    )

    return {
        "MAE": float(mean_absolute_error(y_true, predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, predictions))),
        "R2": float(r2_score(y_true, predictions)),
        "MAPE_percent": (
            float(np.mean(
                np.abs(errors[valid_mape] / y_true[valid_mape])
            ) * 100)
            if valid_mape.any()
            else np.nan
        ),
        "MAPE_valid_observations": int(valid_mape.sum()),
        "Directional_accuracy": directional_accuracy,
        "Directional_coverage": float(directional_mask.mean()),
        "Observations": int(len(y_true)),
    }


def model_definitions(numeric_features):
    definitions = {}

    definitions["LinearRegression"] = (
        make_pipeline(
            LinearRegression(),
            numeric_features,
            True,
        ),
        {},
    )

    definitions["Ridge"] = (
        make_pipeline(
            Ridge(),
            numeric_features,
            True,
        ),
        {
            "model__alpha": [0.1, 1.0, 10.0],
        },
    )

    definitions["Lasso"] = (
        make_pipeline(
            Lasso(max_iter=20000, random_state=RANDOM_STATE),
            numeric_features,
            True,
        ),
        {
            "model__alpha": [0.0001, 0.001, 0.01],
        },
    )

    definitions["RandomForest"] = (
        make_pipeline(
            RandomForestRegressor(
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            numeric_features,
            False,
        ),
        {
            "model__n_estimators": [150, 250],
            "model__max_depth": [8, None],
        },
    )

    definitions["SVR"] = (
        make_pipeline(
            LinearSVR(
                random_state=RANDOM_STATE,
                max_iter=10000,
            ),
            numeric_features,
            True,
        ),
        {
            "model__C": [0.1, 1.0, 10.0],
        },
    )

    try:
        from xgboost import XGBRegressor

        definitions["XGBoost"] = (
            make_pipeline(
                XGBRegressor(
                    objective="reg:squarederror",
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                    tree_method="hist",
                    verbosity=0,
                ),
                numeric_features,
                False,
            ),
            {
                "model__n_estimators": [50],
                "model__max_depth": [2],
                "model__learning_rate": [0.05],
            },
        )

    except ImportError:
        print("WARNING: XGBoost unavailable; skipping XGBoost.")

    return definitions


def extract_feature_importance(fitted_pipeline, model_name):
    estimator = fitted_pipeline.named_steps["model"]

    if not hasattr(estimator, "feature_importances_"):
        return None

    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    names = preprocessor.get_feature_names_out()

    importance = pd.DataFrame({
        "feature": names,
        "importance": estimator.feature_importances_,
    })

    return importance.sort_values(
        "importance",
        ascending=False,
    )


def main():
    print("\n========== PHASE 6: CLASSICAL ML ==========")

    panel, features = load_data()

    train, validation, test = chronological_split(panel)

    print("\nDataset:")
    print("Registered features:", 44)
    print("Selected primary features:", len(features))
    print("Tickers:", panel[TICKER].nunique())

    for name, frame in [
        ("Train", train),
        ("Validation", validation),
        ("Test", test),
    ]:
        print(
            f"{name}: {len(frame):,} rows | "
            f"{frame[DATE].nunique()} dates | "
            f"{frame[DATE].min().date()} to "
            f"{frame[DATE].max().date()}"
        )

    X_train = train[features + [TICKER]]
    y_train = train[TARGET].astype(float)

    X_val = validation[features + [TICKER]]
    y_val = validation[TARGET].astype(float)

    X_test = test[features + [TICKER]]
    y_test = test[TARGET].astype(float)

    cv_splits = make_date_cv(train)

    print("\nChronological CV folds:")
    for i, (tr_idx, va_idx) in enumerate(cv_splits, start=1):
        print(
            f"Fold {i}: train={len(tr_idx):,}, "
            f"validation={len(va_idx):,}, "
            f"validation start="
            f"{train.iloc[va_idx][DATE].min().date()}"
        )

    definitions = model_definitions(features)

    # Random-walk baseline: unchanged price means zero return.
    baseline_predictions = np.zeros(len(y_val))
    baseline_validation = metric_report(y_val, baseline_predictions)

    print("\nRandom-walk validation baseline:")
    print(json.dumps(baseline_validation, indent=2))

    validation_results = []
    fitted_models = {}

    for name, (pipeline, parameter_grid) in definitions.items():
        if name in {"SVR", "XGBoost"}:
            print(f"\nSkipping {name}: deferred due to runtime constraints.")
            continue

        print(f"\nTraining {name}...")

        saved_path = MODEL_DIR / f"{name.lower()}_validation_fitted.joblib"

        if saved_path.exists():
            print("Reusing saved model:", saved_path.name)
            best_model = joblib.load(saved_path)
            cv_mae = np.nan
            best_params = "Previously trained model"
        else:
            search = GridSearchCV(
                estimator=pipeline,
                param_grid=parameter_grid,
                scoring="neg_mean_absolute_error",
                cv=cv_splits,
                n_jobs=1,
                refit=True,
                verbose=1,
                error_score="raise",
            )

            search.fit(X_train, y_train)
            best_model = search.best_estimator_
            cv_mae = float(-search.best_score_)
            best_params = str(search.best_params_)

        val_predictions = best_model.predict(X_val)

        metrics = metric_report(y_val, val_predictions)
        metrics["Model"] = name
        metrics["CV_MAE"] = cv_mae
        metrics["Best_parameters"] = best_params

        validation_results.append(metrics)
        fitted_models[name] = best_model

        print("Best parameters:", best_params)
        print("Validation MAE:", metrics["MAE"])

        joblib.dump(best_model, saved_path)

        importance = extract_feature_importance(best_model, name)

        if importance is not None:
            importance.to_csv(
                REPORT_DIR / f"{name.lower()}_feature_importance.csv",
                index=False,
            )

    validation_leaderboard = pd.DataFrame(validation_results)
    validation_leaderboard = validation_leaderboard.sort_values("MAE")

    validation_leaderboard.to_csv(
        REPORT_DIR / "validation_leaderboard.csv",
        index=False,
    )

    print("\n========== VALIDATION LEADERBOARD ==========")
    print(
        validation_leaderboard[
            ["Model", "CV_MAE", "MAE", "RMSE", "R2",
             "Directional_accuracy", "Directional_coverage"]
        ].to_string(index=False)
    )

    # Include baseline in validation comparison.
    baseline_row = {
        "Model": "ZeroReturnBaseline",
        **baseline_validation,
    }

    validation_comparison = pd.concat(
        [
            validation_leaderboard,
            pd.DataFrame([baseline_row]),
        ],
        ignore_index=True,
    ).sort_values("MAE")

    validation_comparison.to_csv(
        REPORT_DIR / "validation_comparison_with_baseline.csv",
        index=False,
    )

    # Select using validation MAE, not test performance.
    best_name = str(validation_leaderboard.iloc[0]["Model"])
    best_pipeline = fitted_models[best_name]

    print("\nSelected model:", best_name)

    # Refit selected hyperparameters on train + validation.
    development = pd.concat(
        [train, validation],
        ignore_index=True,
    ).sort_values([DATE, TICKER]).reset_index(drop=True)

    X_development = development[features + [TICKER]]
    y_development = development[TARGET].astype(float)

    X_final_test = test[features + [TICKER]]

    final_model = best_pipeline
    final_model.fit(X_development, y_development)

    test_predictions = final_model.predict(X_final_test)

    test_metrics = metric_report(y_test, test_predictions)
    test_metrics["Model"] = best_name

    baseline_test_metrics = metric_report(
        y_test,
        np.zeros(len(y_test)),
    )
    baseline_test_metrics["Model"] = "ZeroReturnBaseline"

    test_comparison = pd.DataFrame([
        test_metrics,
        baseline_test_metrics,
    ])

    test_comparison.to_csv(
        REPORT_DIR / "test_leaderboard.csv",
        index=False,
    )

    joblib.dump(
        final_model,
        MODEL_DIR / f"{best_name.lower()}_final.joblib",
    )

    predictions = test[
        [DATE, TARGET_DATE, TICKER, TARGET]
    ].copy()

    predictions["prediction"] = test_predictions
    predictions["baseline_prediction"] = 0.0

    predictions.to_parquet(
        REPORT_DIR / "test_predictions.parquet",
        index=False,
    )

    summary = {
        "selected_model": best_name,
        "feature_count": len(features),
        "features": features,
        "train_rows": len(train),
        "validation_rows": len(validation),
        "test_rows": len(test),
        "cv_folds": N_SPLITS,
        "test_metrics": test_metrics,
        "baseline_test_metrics": baseline_test_metrics,
        "notes": [
            "Model selection used validation MAE.",
            "Test set evaluated after model selection.",
            "Preprocessing was fitted inside each CV fold.",
            "CV folds were grouped by global trading dates.",
            "Training labels crossing fold boundaries were purged.",
            "MAPE excludes near-zero actual returns.",
            "Directional accuracy excludes zero predictions; coverage is reported.",
            "Treasury variables excluded from the primary feature set.",
            "SHAP, walk-forward evaluation and Diebold-Mariano remain separate tasks.",
        ],
    }

    with open(
        REPORT_DIR / "ml_run_summary.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(summary, f, indent=2, default=str)

    print("\n========== FINAL TEST COMPARISON ==========")
    print(test_comparison.to_string(index=False))

    print("\nSaved models:", MODEL_DIR)
    print("Saved reports:", REPORT_DIR)
    print("\nClassical ML pipeline completed.")


if __name__ == "__main__":
    main()
