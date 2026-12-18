"""Interactive Streamlit dashboard for Crypto & Precious Metals Volatility Forecasting."""

import json
import os

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import tensorflow as tf

from pipeline import DATA_DIR, build_dataset
from train import FEATURES, MODELS_DIR, TARGET_COL_IDX, WINDOW_SIZE, train_models

ASSET_MAP = {
    "Bitcoin (BTC-USD)": "BTC-USD",
    "Ethereum (ETH-USD)": "ETH-USD",
    "Gold Futures (GC=F)": "GC=F",
    "Silver Futures (SI=F)": "SI=F",
}


def inverse_transform_target(scaler, scaled_value: float) -> float:
    """Inverse-transform a single scaled prediction for TARGET_COL_IDX."""
    dummy = np.zeros((1, len(FEATURES)))
    dummy[0, TARGET_COL_IDX] = scaled_value
    unscaled = float(scaler.inverse_transform(dummy)[0, TARGET_COL_IDX])
    return max(unscaled, 0.0)


def load_metrics(ticker: str) -> dict[str, float | str]:
    """Load persisted model benchmark metrics from session state or disk."""
    session_key = f"{ticker}_metrics"
    if session_key in st.session_state:
        return st.session_state[session_key]

    metrics_path = os.path.join(MODELS_DIR, f"{ticker}_metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)
        st.session_state[session_key] = metrics
        return metrics

    return {
        "LR_MAE": "Run Sync",
        "LR_RMSE": "-",
        "RF_MAE": "Run Sync",
        "RF_RMSE": "-",
        "LSTM_MAE": "Run Sync",
        "LSTM_RMSE": "-",
    }


def ensure_artifacts(ticker: str) -> None:
    """Ensure processed dataset and trained model artifacts exist for the ticker."""
    data_path = os.path.join(DATA_DIR, f"{ticker}_processed.csv")
    required_models = [
        os.path.join(MODELS_DIR, f"{ticker}_scaler.pkl"),
        os.path.join(MODELS_DIR, f"{ticker}_lr.pkl"),
        os.path.join(MODELS_DIR, f"{ticker}_rf.pkl"),
        os.path.join(MODELS_DIR, f"{ticker}_lstm.keras"),
        os.path.join(MODELS_DIR, f"{ticker}_metrics.json"),
    ]
    missing_data = not os.path.exists(data_path)
    missing_models = any(not os.path.exists(path) for path in required_models)

    if missing_data or missing_models:
        with st.spinner(f"Initializing dataset & models for {ticker}..."):
            if missing_data:
                build_dataset(ticker)
            st.session_state[f"{ticker}_metrics"] = train_models(ticker)


def inject_futuristic_theme(selected_label: str, ticker: str) -> None:
    """Inject animated cyber-grid background, glassmorphism cards, and neon HUD styling."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap');

        @keyframes auroraFloat {
            0% { background-position: 0% 50%, 100% 20%, 50% 100%, 0 0, 0 0; }
            50% { background-position: 25% 30%, 75% 60%, 35% 80%, 24px 24px, 24px 24px; }
            100% { background-position: 0% 50%, 100% 20%, 50% 100%, 48px 48px, 48px 48px; }
        }

        @keyframes pulseGlow {
            0%, 100% { opacity: 1; box-shadow: 0 0 8px #00f0ff, 0 0 18px #00f0ff; }
            50% { opacity: 0.45; box-shadow: 0 0 4px #00f0ff; }
        }

        @keyframes borderFlow {
            0% { background-position: 0% 50%; }
            100% { background-position: 200% 50%; }
        }

        html, body, [data-testid="stAppViewContainer"] {
            font-family: 'Space Grotesk', system-ui, -apple-system, sans-serif;
            color: #e2e8f0;
        }

        [data-testid="stAppViewContainer"] {
            background-color: #030712;
            background-image:
                radial-gradient(circle at 15% 20%, rgba(0, 240, 255, 0.16) 0%, transparent 42%),
                radial-gradient(circle at 85% 15%, rgba(168, 85, 247, 0.18) 0%, transparent 45%),
                radial-gradient(circle at 55% 85%, rgba(0, 255, 163, 0.12) 0%, transparent 45%),
                linear-gradient(rgba(0, 240, 255, 0.045) 1px, transparent 1px),
                linear-gradient(90deg, rgba(0, 240, 255, 0.045) 1px, transparent 1px);
            background-size: 140% 140%, 140% 140%, 140% 140%, 48px 48px, 48px 48px;
            animation: auroraFloat 22s ease-in-out infinite;
        }

        [data-testid="stHeader"] {
            background: rgba(3, 7, 18, 0.55);
            backdrop-filter: blur(12px);
            border-bottom: 1px solid rgba(0, 240, 255, 0.14);
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(7, 13, 30, 0.90) 0%, rgba(4, 8, 20, 0.94) 100%);
            backdrop-filter: blur(18px);
            border-right: 1px solid rgba(0, 240, 255, 0.22);
            box-shadow: 4px 0 28px rgba(0, 240, 255, 0.07);
        }

        [data-testid="stSidebar"] * {
            color: #e2e8f0;
        }

        .hud-banner {
            position: relative;
            padding: 1.2rem 1.5rem;
            border-radius: 16px;
            background: linear-gradient(135deg, rgba(10, 18, 38, 0.82), rgba(16, 28, 58, 0.62));
            backdrop-filter: blur(16px);
            border: 1px solid rgba(0, 240, 255, 0.30);
            box-shadow: 0 0 32px rgba(0, 240, 255, 0.10), inset 0 1px 0 rgba(255, 255, 255, 0.08);
            margin-bottom: 1.25rem;
            overflow: hidden;
        }

        .hud-banner::before {
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 2px;
            background: linear-gradient(90deg, #00f0ff, #a855f7, #00ffa3, #00f0ff);
            background-size: 200% 100%;
            animation: borderFlow 5s linear infinite;
        }

        .hud-eyebrow {
            display: flex;
            align-items: center;
            gap: 10px;
            font-size: 0.78rem;
            letter-spacing: 0.16em;
            text-transform: uppercase;
            color: #00f0ff;
            font-weight: 600;
            margin-bottom: 0.35rem;
        }

        .hud-dot {
            width: 9px;
            height: 9px;
            border-radius: 50%;
            background: #00f0ff;
            display: inline-block;
            animation: pulseGlow 1.8s ease-in-out infinite;
        }

        .hud-title {
            font-family: 'Orbitron', 'Space Grotesk', sans-serif;
            font-size: 1.9rem;
            font-weight: 800;
            margin: 0;
            background: linear-gradient(90deg, #ffffff 0%, #7dd3fc 50%, #00ffa3 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            letter-spacing: 0.02em;
        }

        .hud-subtitle {
            margin: 0.4rem 0 0 0;
            color: #94a3b8;
            font-size: 0.95rem;
        }

        .hud-badge {
            display: inline-block;
            margin-left: 8px;
            padding: 2px 10px;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            color: #00ffa3;
            background: rgba(0, 255, 163, 0.12);
            border: 1px solid rgba(0, 255, 163, 0.35);
        }

        [data-testid="stMetric"] {
            background: linear-gradient(160deg, rgba(12, 22, 46, 0.78), rgba(7, 13, 28, 0.85));
            backdrop-filter: blur(14px);
            border: 1px solid rgba(0, 240, 255, 0.24);
            border-radius: 14px;
            padding: 0.95rem 1.1rem;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.38), inset 0 1px 0 rgba(255, 255, 255, 0.06);
            transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
        }

        [data-testid="stMetric"]:hover {
            transform: translateY(-3px);
            border-color: rgba(0, 240, 255, 0.65);
            box-shadow: 0 0 26px rgba(0, 240, 255, 0.22);
        }

        [data-testid="stMetricLabel"] {
            color: #94a3b8 !important;
            font-size: 0.82rem;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }

        [data-testid="stMetricValue"] {
            color: #f8fafc !important;
            font-family: 'Orbitron', 'Space Grotesk', sans-serif;
            font-size: 1.45rem !important;
        }

        .stButton > button {
            width: 100%;
            background: linear-gradient(135deg, rgba(0, 240, 255, 0.16), rgba(168, 85, 247, 0.20));
            color: #f8fafc;
            border: 1px solid rgba(0, 240, 255, 0.45);
            border-radius: 10px;
            font-weight: 600;
            letter-spacing: 0.02em;
            transition: all 0.2s ease;
            box-shadow: 0 0 14px rgba(0, 240, 255, 0.12);
        }

        .stButton > button:hover {
            border-color: #00ffa3;
            color: #ffffff;
            box-shadow: 0 0 22px rgba(0, 255, 163, 0.30);
            transform: translateY(-1px);
        }

        [data-testid="stPlotlyChart"],
        [data-testid="stTable"],
        [data-testid="stDataFrame"] {
            background: rgba(8, 15, 34, 0.65);
            backdrop-filter: blur(12px);
            border: 1px solid rgba(0, 240, 255, 0.18);
            border-radius: 14px;
            padding: 0.5rem;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
        }

        h2, h3, .stSubheader {
            color: #e0f2fe !important;
            letter-spacing: 0.02em;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="hud-banner">
            <div class="hud-eyebrow">
                <span class="hud-dot"></span>
                <span>QUANT VOLATILITY ENGINE // LIVE NEURAL TELEMETRY</span>
                <span class="hud-badge">{selected_label} · {ticker}</span>
            </div>
            <h1 class="hud-title">Crypto &amp; Precious Metals Volatility Forecaster</h1>
            <p class="hud-subtitle">
                Automated market ingestion (yfinance), VADER news polarity scoring, and
                Linear Regression / Random Forest / TensorFlow-Keras LSTM benchmarking.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Crypto & Metals Volatility Forecaster",
        layout="wide",
    )

    # --- SIDEBAR CONTROLS & AUTOMATION ---
    st.sidebar.header("⚙️ Pipeline Controls")
    selected_label = st.sidebar.selectbox("Select Asset", list(ASSET_MAP.keys()))
    ticker = ASSET_MAP[selected_label]
    inject_futuristic_theme(selected_label, ticker)

    if st.sidebar.button("🔄 Sync Live Data & Retrain Models"):
        with st.spinner(f"Fetching market data & news for {ticker}..."):
            build_dataset(ticker)
        with st.spinner("Training Linear Regression, Random Forest & Keras LSTM..."):
            st.session_state[f"{ticker}_metrics"] = train_models(ticker)
        st.sidebar.success("Pipeline updated successfully!")

    if st.sidebar.button("🌐 Sync & Train All Assets"):
        for label, asset_ticker in ASSET_MAP.items():
            with st.spinner(f"Updating {label}..."):
                build_dataset(asset_ticker)
                st.session_state[f"{asset_ticker}_metrics"] = train_models(asset_ticker)
        st.sidebar.success("All assets updated successfully!")

    # Ensure data & models exist on first load
    ensure_artifacts(ticker)

    df = pd.read_csv(os.path.join(DATA_DIR, f"{ticker}_processed.csv"), index_col=0)
    ticker_news_path = os.path.join(DATA_DIR, f"{ticker}_news.csv")
    fallback_news_path = os.path.join(DATA_DIR, "latest_news.csv")
    if os.path.exists(ticker_news_path):
        news_df = pd.read_csv(ticker_news_path)
    elif os.path.exists(fallback_news_path):
        news_df = pd.read_csv(fallback_news_path)
    else:
        news_df = pd.DataFrame()

    # --- LOAD MODELS & GENERATE LIVE FORECAST ---
    scaler = joblib.load(os.path.join(MODELS_DIR, f"{ticker}_scaler.pkl"))
    lr_model = joblib.load(os.path.join(MODELS_DIR, f"{ticker}_lr.pkl"))
    rf_model = joblib.load(os.path.join(MODELS_DIR, f"{ticker}_rf.pkl"))
    lstm_model = tf.keras.models.load_model(os.path.join(MODELS_DIR, f"{ticker}_lstm.keras"))

    recent_window = df[FEATURES].tail(WINDOW_SIZE).values
    scaled_window = scaler.transform(recent_window)

    lstm_pred_scaled = float(
        lstm_model.predict(scaled_window.reshape(1, WINDOW_SIZE, len(FEATURES)), verbose=0)[0][0]
    )
    rf_pred_scaled = float(rf_model.predict(scaled_window.reshape(1, -1))[0])
    lr_pred_scaled = float(lr_model.predict(scaled_window.reshape(1, -1))[0])

    lstm_vol_forecast = inverse_transform_target(scaler, lstm_pred_scaled)
    rf_vol_forecast = inverse_transform_target(scaler, rf_pred_scaled)
    lr_vol_forecast = inverse_transform_target(scaler, lr_pred_scaled)

    current_price = float(df["Close"].iloc[-1])
    current_vol = float(df["Volatility_7D"].iloc[-1])
    current_rsi = float(df["RSI_14"].iloc[-1])
    avg_sentiment = float(df["Sentiment"].iloc[-1])

    # --- TOP KPI METRICS ---
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Latest Close Price", f"${current_price:,.2f}")
    col2.metric("Current 7D Volatility", f"{current_vol:.2%}")
    col3.metric(
        "LSTM Next-Day Volatility",
        f"{lstm_vol_forecast:.2%}",
        delta=f"{(lstm_vol_forecast - current_vol):.2%}",
    )
    col4.metric("14D RSI", f"{current_rsi:.1f}")
    col5.metric(
        "Live News Sentiment",
        f"{avg_sentiment:+.2f}",
        help="-1 (Bearish) to +1 (Bullish)",
    )

    # --- INTERACTIVE PLOTLY CHART ---
    st.subheader(f"{selected_label} — Price Action, Rolling Volatility & RSI")
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.52, 0.28, 0.20],
    )

    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            increasing_line_color="#00FFA3",
            decreasing_line_color="#FF3366",
            name="Price",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["SMA_14"],
            line=dict(color="#FFB800", width=1.8),
            name="14D SMA",
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["Volatility_7D"],
            line=dict(color="#00F0FF", width=2),
            fill="tozeroy",
            fillcolor="rgba(0, 240, 255, 0.08)",
            name="7D Volatility",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["Volatility_21D"],
            line=dict(color="#FF2E93", width=1.8),
            name="21D Volatility",
        ),
        row=2,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["RSI_14"],
            line=dict(color="#A855F7", width=1.8),
            name="14D RSI",
        ),
        row=3,
        col=1,
    )
    fig.add_hline(y=70, line_dash="dash", line_color="#FF3366", row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="#00FFA3", row=3, col=1)

    fig.update_yaxes(title_text="Price ($)", gridcolor="rgba(0, 240, 255, 0.08)", row=1, col=1)
    fig.update_yaxes(
        title_text="Ann. Vol",
        tickformat=".0%",
        gridcolor="rgba(0, 240, 255, 0.08)",
        row=2,
        col=1,
    )
    fig.update_yaxes(
        title_text="RSI",
        range=[0, 100],
        gridcolor="rgba(0, 240, 255, 0.08)",
        row=3,
        col=1,
    )
    fig.update_xaxes(gridcolor="rgba(0, 240, 255, 0.06)")
    fig.update_layout(
        height=720,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(6, 12, 28, 0.55)",
        font=dict(color="#cbd5e1"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=40, b=20),
        xaxis_rangeslider_visible=False,
    )
    st.plotly_chart(fig, use_container_width=True)

    # --- MODEL BENCHMARKS & LIVE HEADLINES ---
    left_col, right_col = st.columns([1, 1.5])

    with left_col:
        st.subheader("🤖 Model Comparison (Scaled Error)")
        metrics = load_metrics(ticker)
        comp_df = pd.DataFrame(
            {
                "Model": ["Linear Regression", "Random Forest", "Keras LSTM"],
                "MAE": [metrics["LR_MAE"], metrics["RF_MAE"], metrics["LSTM_MAE"]],
                "RMSE": [metrics["LR_RMSE"], metrics["RF_RMSE"], metrics["LSTM_RMSE"]],
            }
        )
        st.table(comp_df)
        st.info(
            f"**Linear Regression:** {lr_vol_forecast:.2%} | "
            f"**Random Forest:** {rf_vol_forecast:.2%} | "
            f"**LSTM:** {lstm_vol_forecast:.2%}"
        )

    with right_col:
        st.subheader("📰 Live Financial Headlines & Sentiment")
        if not news_df.empty and {"title", "sentiment"}.issubset(news_df.columns):
            display_cols = [c for c in ["title", "published", "sentiment"] if c in news_df.columns]
            st.dataframe(news_df[display_cols].head(8), use_container_width=True)
        else:
            st.info("No headlines available yet. Click 'Sync Live Data & Retrain Models' to fetch news.")


if __name__ == "__main__":
    main()

