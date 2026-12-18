"""Model training and benchmarking: Linear Regression, Random Forest, and Keras LSTM."""

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.models import Sequential

from pipeline import ASSETS, DATA_DIR

MODELS_DIR = "models"
WINDOW_SIZE = 30
FEATURES = [
    "Close",
    "Volume",
    "Log_Return",
    "Volatility_7D",
    "Volatility_21D",
    "RSI_14",
    "Sentiment",
]
TARGET_FEATURE = "Volatility_7D"
TARGET_COL_IDX = FEATURES.index(TARGET_FEATURE)


def create_sequences(
    data: np.ndarray, target_col_idx: int, window: int = WINDOW_SIZE
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a 2D feature array into 3D lookback sequences and next-step targets."""
    X, y = [], []
    for i in range(window, len(data)):
        X.append(data[i - window : i])
        y.append(data[i, target_col_idx])
    return np.array(X), np.array(y)


def _evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """Return rounded (MAE, RMSE) for a prediction vector."""
    mae = round(float(mean_absolute_error(y_true, y_pred)), 4)
    rmse = round(float(root_mean_squared_error(y_true, y_pred)), 4)
    return mae, rmse


def train_models(ticker: str = "BTC-USD", window: int = WINDOW_SIZE) -> dict[str, float]:
    """Train Linear Regression, Random Forest, and Keras LSTM models and persist artifacts."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    np.random.seed(42)
    tf.random.set_seed(42)

    csv_path = os.path.join(DATA_DIR, f"{ticker}_processed.csv")
    df = pd.read_csv(csv_path, index_col=0)
    data = df[FEATURES].values

    if len(data) <= window + 10:
        raise ValueError(
            f"Not enough rows ({len(data)}) for ticker '{ticker}' with window={window}."
        )

    total_sequences = len(data) - window
    split = int(total_sequences * 0.8)
    train_cutoff = window + split

    # Fit scaler strictly on training rows to avoid look-ahead data leakage.
    scaler = MinMaxScaler()
    scaler.fit(data[:train_cutoff])
    scaled_data = scaler.transform(data)

    X, y = create_sequences(scaled_data, TARGET_COL_IDX, window=window)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    X_train_flat = X_train.reshape(X_train.shape[0], -1)
    X_test_flat = X_test.reshape(X_test.shape[0], -1)

    # 1. Baseline: Linear Regression
    lr = LinearRegression()
    lr.fit(X_train_flat, y_train)
    lr_preds = lr.predict(X_test_flat)
    lr_mae, lr_rmse = _evaluate_predictions(y_test, lr_preds)

    # 2. Tree Ensemble: Random Forest
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train_flat, y_train)
    rf_preds = rf.predict(X_test_flat)
    rf_mae, rf_rmse = _evaluate_predictions(y_test, rf_preds)

    # 3. Deep Learning: TensorFlow / Keras LSTM
    lstm = Sequential(
        [
            Input(shape=(window, len(FEATURES))),
            LSTM(64, return_sequences=True),
            Dropout(0.2),
            LSTM(32, return_sequences=False),
            Dropout(0.2),
            Dense(16, activation="relu"),
            Dense(1),
        ]
    )
    lstm.compile(optimizer="adam", loss="mse")
    early_stop = EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True
    )
    lstm.fit(
        X_train,
        y_train,
        epochs=25,
        batch_size=16,
        validation_split=0.1,
        callbacks=[early_stop],
        verbose=0,
    )
    lstm_preds = lstm.predict(X_test, verbose=0).flatten()
    lstm_mae, lstm_rmse = _evaluate_predictions(y_test, lstm_preds)

    metrics = {
        "LR_MAE": lr_mae,
        "LR_RMSE": lr_rmse,
        "RF_MAE": rf_mae,
        "RF_RMSE": rf_rmse,
        "LSTM_MAE": lstm_mae,
        "LSTM_RMSE": lstm_rmse,
    }

    # Save trained artifacts & evaluation metrics
    lstm.save(os.path.join(MODELS_DIR, f"{ticker}_lstm.keras"))
    joblib.dump(rf, os.path.join(MODELS_DIR, f"{ticker}_rf.pkl"))
    joblib.dump(lr, os.path.join(MODELS_DIR, f"{ticker}_lr.pkl"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, f"{ticker}_scaler.pkl"))
    with open(os.path.join(MODELS_DIR, f"{ticker}_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


if __name__ == "__main__":
    for asset in ASSETS:
        csv_path = os.path.join(DATA_DIR, f"{asset}_processed.csv")
        if os.path.exists(csv_path):
            print(asset, train_models(asset))
        else:
            print(f"Skipping {asset}: {csv_path} not found. Run pipeline.py first.")

