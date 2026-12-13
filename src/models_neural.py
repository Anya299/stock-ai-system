from pathlib import Path
import json
import copy
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.neural_network import MLPRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/20261205T145030Z/neural"
MODEL_DIR = ROOT / "models/neural"
REPORT_DIR = ROOT / "reports/neural"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
MAX_EPOCHS = 40
PATIENCE = 12

def load_split(name):
    data = np.load(DATA / f"{name}_sequences_26f.npz")
    X = data["X"].astype(np.float32)
    y_scaled = data["y_scaled"].astype(np.float32)
    y_actual = data["y_actual"].astype(np.float64)

    X = X.reshape(X.shape[0], -1)

    return X, y_scaled, y_actual

print("Loading sequence datasets...")

X_train, y_train, _ = load_split("train")
X_val, y_val, y_val_actual = load_split("validation")
X_test, y_test, y_test_actual = load_split("test")

print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)

model = MLPRegressor(
    hidden_layer_sizes=(32, 16),
    activation="relu",
    solver="adam",
    alpha=0.001,
    batch_size=1024,
    learning_rate_init=0.001,
    max_iter=1,
    shuffle=False,
    random_state=SEED,
    warm_start=True,
    tol=0.0,
    n_iter_no_change=MAX_EPOCHS + 1
)

target_scaler = joblib.load(
    ROOT / "data/processed/20261205T145030Z/features/target_scaler.joblib"
)

best_val_mae = float("inf")
best_epoch = 0
best_model = None
wait = 0

history = []

print("\nStarting training...")

for epoch in range(1, MAX_EPOCHS + 1):

    model.partial_fit(X_train, y_train)

    val_scaled_pred = model.predict(X_val)

    val_pred = target_scaler.inverse_transform(
        val_scaled_pred.reshape(-1, 1)
    ).ravel()

    val_mae = mean_absolute_error(y_val_actual, val_pred)
    val_rmse = np.sqrt(
        mean_squared_error(y_val_actual, val_pred)
    )

    train_scaled_pred = model.predict(X_train[:min(4000, len(X_train))])
    train_actual = target_scaler.inverse_transform(
        y_train[:len(train_scaled_pred)].reshape(-1, 1)
    ).ravel()

    train_actual_pred = target_scaler.inverse_transform(
        train_scaled_pred.reshape(-1, 1)
    ).ravel()

    train_mae = mean_absolute_error(
        train_actual, train_actual_pred
    )

    history.append({
        "epoch": epoch,
        "train_mae_sample": float(train_mae),
        "validation_mae": float(val_mae),
        "validation_rmse": float(val_rmse)
    })

    print(
        f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
        f"Train MAE(sample): {train_mae:.6f} | "
        f"Validation MAE: {val_mae:.6f} | "
        f"Validation RMSE: {val_rmse:.6f}"
    )

    if val_mae < best_val_mae:
        best_val_mae = val_mae
        best_epoch = epoch
        best_model = copy.deepcopy(model)
        wait = 0
    else:
        wait += 1

    if wait >= PATIENCE:
        print(f"\nEarly stopping at epoch {epoch}.")
        break

if best_model is None:
    raise RuntimeError("No valid model checkpoint was created.")

model_path = MODEL_DIR / "mlp_sequence_best.joblib"
joblib.dump(best_model, model_path)

print("\nRestoring best validation checkpoint:", best_epoch)

test_scaled_pred = best_model.predict(X_test)

test_pred = target_scaler.inverse_transform(
    test_scaled_pred.reshape(-1, 1)
).ravel()

def calculate_metrics(y_true, y_pred):
    nonzero = np.abs(y_true) > 1e-8

    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "Directional_accuracy": float(
            np.mean(np.sign(y_true) == np.sign(y_pred))
        ),
        "Directional_coverage": float(
            np.mean(np.abs(y_pred) > 1e-12)
        ),
        "MAPE_percent": float(
            np.mean(np.abs(
                (y_true[nonzero] - y_pred[nonzero]) /
                y_true[nonzero]
            )) * 100
        ),
        "Observations": int(len(y_true))
    }

metrics = calculate_metrics(y_test_actual, test_pred)
baseline = calculate_metrics(
    y_test_actual,
    np.zeros_like(y_test_actual)
)

metadata = pd.read_csv(DATA / "test_metadata.csv")

predictions = metadata.copy()
predictions["actual_return"] = y_test_actual
predictions["predicted_return"] = test_pred
predictions["baseline_prediction"] = 0.0

predictions.to_parquet(
    REPORT_DIR / "mlp_test_predictions.parquet",
    index=False
)

pd.DataFrame(history).to_csv(
    REPORT_DIR / "training_history.csv",
    index=False
)

summary = {
    "model": "FeedForwardSequenceMLP",
    "architecture": "1560 -> 32 -> 16 -> 1",
    "sequence_length": 60,
    "feature_count": 26,
    "optimizer": "Adam",
    "activation": "ReLU",
    "seed": SEED,
    "best_epoch": best_epoch,
    "best_validation_mae": float(best_val_mae),
    "test_metrics": metrics,
    "zero_return_baseline_metrics": baseline,
    "framework": "scikit-learn MLPRegressor",
    "limitations": [
        "Not an LSTM, GRU, BiLSTM or Transformer.",
        "Single seed; multi-seed ensemble not yet evaluated.",
        "Training MAE is measured on a training subset."
    ]
}

(REPORT_DIR / "mlp_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

history_df = pd.DataFrame(history)

plt.figure(figsize=(10, 5))
plt.plot(
    history_df["epoch"],
    history_df["train_mae_sample"],
    label="Training MAE (sample)"
)
plt.plot(
    history_df["epoch"],
    history_df["validation_mae"],
    label="Validation MAE"
)
plt.xlabel("Epoch")
plt.ylabel("MAE (actual log return)")
plt.title("Feed-Forward Sequence MLP Learning Curve")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(REPORT_DIR / "mlp_learning_curve.png", dpi=160)
plt.close()

print("\n========== TEST RESULTS ==========")
print(json.dumps(summary, indent=2))
print("\nSaved model:", model_path)
print("Saved reports:", REPORT_DIR)
