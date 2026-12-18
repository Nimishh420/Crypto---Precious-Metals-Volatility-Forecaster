"""Automated market data ingestion, cleaning, feature engineering, and RSS sentiment pipeline."""

import os
from urllib.parse import quote_plus

import feedparser
import numpy as np
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import yfinance as yf

DATA_DIR = "data"
ASSETS = ["BTC-USD", "ETH-USD", "GC=F", "SI=F"]

ASSET_SEARCH_TERMS = {
    "BTC-USD": "Bitcoin BTC price market volatility",
    "ETH-USD": "Ethereum ETH price market volatility",
    "GC=F": "Gold futures price market volatility",
    "SI=F": "Silver futures price market volatility",
}

NEWS_COLUMNS = ["title", "published", "sentiment"]


def compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Compute the Relative Strength Index (RSI) over a rolling window."""
    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(window=window).mean()
    loss = (-delta.clip(upper=0.0)).rolling(window=window).mean()

    rs = gain / loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))

    # Handle zero-loss / zero-gain edge cases cleanly once the rolling window is populated.
    both_zero = (gain == 0.0) & (loss == 0.0)
    only_loss_zero = (loss == 0.0) & (gain > 0.0)
    rsi = rsi.mask(only_loss_zero, 100.0).mask(both_zero, 50.0)
    return rsi


def fetch_news_sentiment(
    query: str = "gold crypto market volatility",
    ticker: str | None = None,
    max_entries: int = 15,
) -> float:
    """Scrape Google News RSS headlines and compute average VADER compound sentiment."""
    os.makedirs(DATA_DIR, exist_ok=True)
    encoded_query = quote_plus(query)
    url = f"https://news.google.com/rss/search?q={encoded_query}&hl=en-US&gl=US&ceid=US:en"

    analyzer = SentimentIntensityAnalyzer()
    headlines = []
    scores = []

    try:
        feed = feedparser.parse(url)
        entries = getattr(feed, "entries", [])[:max_entries]
    except Exception:
        entries = []

    for entry in entries:
        title = entry.get("title", "").strip()
        if not title:
            continue
        score = float(analyzer.polarity_scores(title)["compound"])
        headlines.append(
            {
                "title": title,
                "published": entry.get("published", ""),
                "sentiment": score,
            }
        )
        scores.append(score)

    avg_sentiment = float(np.mean(scores)) if scores else 0.0
    news_df = pd.DataFrame(headlines, columns=NEWS_COLUMNS)
    news_df.to_csv(os.path.join(DATA_DIR, "latest_news.csv"), index=False)
    if ticker:
        news_df.to_csv(os.path.join(DATA_DIR, f"{ticker}_news.csv"), index=False)
    return avg_sentiment


def build_dataset(ticker: str = "BTC-USD", period: str = "2y") -> pd.DataFrame:
    """Download OHLCV data, align calendar dates, engineer volatility/momentum features, and attach sentiment."""
    os.makedirs(DATA_DIR, exist_ok=True)

    # 1. Pull historical daily prices
    df = yf.download(
        ticker,
        period=period,
        interval="1d",
        progress=False,
        auto_adjust=False,
    )
    if df.empty:
        raise ValueError(f"No market data returned by yfinance for ticker '{ticker}'.")

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()

    # 2. Align to a continuous daily calendar & forward-fill non-trading weekends/holidays (metals)
    full_calendar = pd.date_range(start=df.index.min(), end=df.index.max(), freq="D")
    df = df.reindex(full_calendar)
    df.index.name = "Date"
    df = df.replace([np.inf, -np.inf], np.nan).ffill().bfill()

    # 3. Feature Engineering (Volatility, Trend, & Momentum)
    df["Log_Return"] = np.log(df["Close"] / df["Close"].shift(1))
    df["Volatility_7D"] = df["Log_Return"].rolling(window=7).std() * np.sqrt(252)
    df["Volatility_21D"] = df["Log_Return"].rolling(window=21).std() * np.sqrt(252)
    df["SMA_14"] = df["Close"].rolling(window=14).mean()
    df["RSI_14"] = compute_rsi(df["Close"], window=14)

    # 4. Attach live news sentiment
    search_query = ASSET_SEARCH_TERMS.get(ticker, f"{ticker} price market volatility")
    current_sentiment = fetch_news_sentiment(search_query, ticker=ticker)
    df["Sentiment"] = current_sentiment

    df = df.dropna().copy()
    df.to_csv(os.path.join(DATA_DIR, f"{ticker}_processed.csv"))
    return df


if __name__ == "__main__":
    for asset in ASSETS:
        dataset = build_dataset(asset)
        print(f"Processed dataset saved for {asset} ({len(dataset)} rows)")

