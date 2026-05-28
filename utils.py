# utils.py
import os
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import requests
from datetime import datetime, timedelta

analyzer = SentimentIntensityAnalyzer()
NEWSAPI_KEY="763a91a355ca49e291d8a2a9f5b845bc"

def download_stock(ticker, period="1y", interval="1d"):
    """Download historical stock data from yfinance"""
    df = yf.download(ticker, period=period, interval=interval, progress=False, threads=False)
    if df.empty:
        raise ValueError(f"No data for {ticker}")
    df = df.reset_index().rename(columns={"Date":"date", "Open":"open", "High":"high", "Low":"low", "Close":"close", "Volume":"volume"})
    df['date'] = pd.to_datetime(df['date'])
    df = df[['date','open','high','low','close','volume']]
    return df

def feature_engineer(df):
    """Create simple features used by RandomForest"""
    df = df.copy()
    df['ma5'] = df['close'].rolling(5).mean()
    df['ma10'] = df['close'].rolling(10).mean()
    df['ma20'] = df['close'].rolling(20).mean()
    df['pct_change'] = df['close'].pct_change()
    df['vol_change'] = df['volume'].pct_change()
    df = df.fillna(method='bfill').fillna(0)
    return df

def prepare_rf_Xy(df):
    """Prepare X and y for RandomForest (predict next day open and close)"""
    df = feature_engineer(df)
    # Shift target to next day
    df['next_open'] = df['open'].shift(-1)
    df['next_close'] = df['close'].shift(-1)
    df = df.dropna().reset_index(drop=True)
    Xcols = ['open','high','low','close','volume','ma5','ma10','ma20','pct_change','vol_change']
    X = df[Xcols].values
    y_open = df['next_open'].values
    y_close = df['next_close'].values
    return X, y_open, y_close, df

def create_lstm_sequences(series, seq_len=60):
    X, y = [], []
    for i in range(len(series) - seq_len):
        X.append(series[i:i+seq_len])
        y.append(series[i+seq_len])
    X = np.array(X)
    y = np.array(y)
    X = X.reshape((X.shape[0], X.shape[1], 1))
    return X, y

def prepare_lstm(df, feature='open', seq_len=60, split_ratio=0.8):
    """Return scaler, X_train, y_train, X_val, y_val, full_series"""
    series = df[feature].values.reshape(-1,1).astype('float32')
    scaler = MinMaxScaler(feature_range=(0,1))
    series_scaled = scaler.fit_transform(series)
    X, y = create_lstm_sequences(series_scaled, seq_len=seq_len)
    split = int(len(X) * split_ratio)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    return scaler, X_train, y_train, X_val, y_val, series_scaled

def fetch_news_sentiment(query, NEWSAPI_KEY, page_size=5):
    """Fetch recent news using NewsAPI and compute sentiment scores via VADER"""
    if not NEWSAPI_KEY:
        return []
    url = "https://newsapi.org/v2/everything"
    params = {
        "q": query,
        "language": "en",
        "sortBy": "publishedAt",
        "pageSize": page_size,
        "apiKey": NEWSAPI_KEY
    }
    try:
        r = requests.get(url, params=params, timeout=10)
        res = r.json()
        articles = res.get("articles", [])
    except Exception:
        articles = []

    results = []
    for a in articles:
        text = (a.get('title') or '') + ". " + (a.get('description') or '')
        sent = analyzer.polarity_scores(text)
        results.append({
            "title": a.get('title'),
            "description": a.get('description'),
            "url": a.get('url'),
            "publishedAt": a.get('publishedAt'),
            "sentiment": sent
        })
    return results

def format_money(x):
    try:
        return f"{float(x):,.2f}"
    except:
        return str(x)
