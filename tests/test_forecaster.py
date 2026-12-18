"""Smoke and unit tests for pipeline feature engineering, sequence creation, and saved artifacts."""

import json
import os

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from pipeline import ASSETS, DATA_DIR, compute_rsi
from train import FEATURES, MODELS_DIR, TARGET_COL_IDX, WINDOW_SIZE, create_sequences


def test_compute_rsi_bounds_and_edge_cases():
    rising = pd.Series(np.linspace(10.0, 50.0, 30))
    rsi_rising = compute_rsi(rising, window=14).dropna()
    assert (rsi_rising == 100.0).all()

    flat = pd.Series([100.0] * 30)
    rsi_flat = compute_rsi(flat, window=14).dropna()
    assert (rsi_flat == 50.0).all()


def test_create_sequences_shapes():
    arr = np.arange(50 * len(FEATURES), dtype=float).reshape(50, len(FEATURES))
    X, y = create_sequences(arr, TARGET_COL_IDX, window=WINDOW_SIZE)
    assert X.shape == (20, WINDOW_SIZE, len(FEATURES))
    assert y.shape == (20,)
    assert np.isclose(y[0], arr[WINDOW_SIZE, TARGET_COL_IDX])


def test_processed_datasets_are_continuous_and_clean():
    for ticker in ASSETS:
        csv_path = os.path.join(DATA_DIR, f"{ticker}_processed.csv")
        assert os.path.exists(csv_path), f"Missing dataset for {ticker}"
        df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
        assert not df[FEATURES].isna().any().any()
        diffs = df.index.to_series().diff().dropna().dt.days
        assert (diffs == 1).all(), f"Non-daily gap found in {ticker}"


def test_saved_models_and_forecasts():
    for ticker in ASSETS:
        df = pd.read_csv(os.path.join(DATA_DIR, f"{ticker}_processed.csv"), index_col=0)
        scaler = joblib.load(os.path.join(MODELS_DIR, f"{ticker}_scaler.pkl"))
        lr_model = joblib.load(os.path.join(MODELS_DIR, f"{ticker}_lr.pkl"))
        rf_model = joblib.load(os.path.join(MODELS_DIR, f"{ticker}_rf.pkl"))
        lstm_model = tf.keras.models.load_model(os.path.join(MODELS_DIR, f"{ticker}_lstm.keras"))

        with open(os.path.join(MODELS_DIR, f"{ticker}_metrics.json"), "r", encoding="utf-8") as f:
            metrics = json.load(f)

        for key in ["LR_MAE", "LR_RMSE", "RF_MAE", "RF_RMSE", "LSTM_MAE", "LSTM_RMSE"]:
            assert key in metrics
            assert np.isfinite(metrics[key])

        recent = scaler.transform(df[FEATURES].tail(WINDOW_SIZE).values)
        lr_pred = lr_model.predict(recent.reshape(1, -1))[0]
        rf_pred = rf_model.predict(recent.reshape(1, -1))[0]
        lstm_pred = lstm_model.predict(recent.reshape(1, WINDOW_SIZE, len(FEATURES)), verbose=0)[0][0]
        assert all(np.isfinite([lr_pred, rf_pred, lstm_pred]))


def test_streamlit_app_renders_without_errors():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file("app.py", default_timeout=60)
    at.run()
    assert not at.exception
    assert len(at.metric) == 5
    assert len(at.table) == 1
    assert len(at.dataframe) == 1


