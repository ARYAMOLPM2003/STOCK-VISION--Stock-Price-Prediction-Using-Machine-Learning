# train.py

import yfinance as yf
import pandas as pd
import numpy as np
import os
import joblib
import argparse
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

def download_stock(ticker, period="2y", interval="1d"):
    # Download single ticker only
    df = yf.download(ticker, period=period, interval=interval, auto_adjust=True)

    if df.empty:
        print(f"⚠ No data returned for {ticker}")
        return None

    df.reset_index(inplace=True)

    # ✅ If MultiIndex like ('Open', 'AAPL'), flatten it
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0].lower() for col in df.columns]
    else:
        df.columns = df.columns.str.lower()

    # ✅ Fix columns that have ticker suffix, like open_aapl → open
    df.columns = [col.replace(f"_{ticker.lower()}", "") for col in df.columns]

    required_cols = ['date', 'open', 'high', 'low', 'close', 'volume']
    if not all(col in df.columns for col in required_cols):
        print(f"⚠ Missing required columns for {ticker}. Available columns: {df.columns}")
        return None

    return df




def feature_engineer(df):
    df['ma5'] = df['close'].rolling(window=5).mean()
    df['ma10'] = df['close'].rolling(window=10).mean()
    df['ma20'] = df['close'].rolling(window=20).mean()
    df['pct_change'] = df['close'].pct_change()
    df['vol_change'] = df['volume'].pct_change()
    df = df.dropna()
    return df

def prepare_rf_xy(df):
    df = feature_engineer(df)
    features = ['open', 'high', 'low', 'close', 'volume',
                'ma5', 'ma10', 'ma20', 'pct_change', 'vol_change']
    X = df[features]
    y_open = df['open'].shift(-1).dropna()   # Next day open
    y_close = df['close'].shift(-1).dropna()  # Next day close
    X = X[:-1]  # Align
    return X, y_open, y_close

def prepare_lstm_data(df, seq_length=60):
    data = df['open'].values.reshape(-1, 1)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)

    X, y = [], []
    for i in range(seq_length, len(scaled_data)):
        X.append(scaled_data[i-seq_length:i, 0])
        y.append(scaled_data[i, 0])
    X, y = np.array(X), np.array(y)
    return scaler, X.reshape(X.shape[0], X.shape[1], 1), y

def build_lstm_model(input_shape):
    model = Sequential()
    model.add(LSTM(50, return_sequences=True, input_shape=input_shape))
    model.add(Dropout(0.2))
    model.add(LSTM(50))
    model.add(Dropout(0.2))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model


def train_models(ticker_list):
    os.makedirs("models", exist_ok=True)

    # --- Train Random Forest on Combined Data ---
    all_data = []
    for ticker in ticker_list:
        df = download_stock(ticker)
        if df is None:
            print(f"❌ Skipping {ticker}, data not found.")
            continue

        df = feature_engineer(df)
        df['ticker'] = ticker
        all_data.append(df)
        print(f"✅ Data ready for {ticker}")


    if not all_data:
        print("No data loaded. Exiting.")
        return

    combined_df = pd.concat(all_data, ignore_index=True)
    X_rf, y_open, y_close = prepare_rf_xy(combined_df)

    print("🚀 Training Random Forest...")
    rf_open = RandomForestRegressor(n_estimators=200, random_state=42)
    rf_close = RandomForestRegressor(n_estimators=200, random_state=42)

    rf_open.fit(X_rf, y_open)
    rf_close.fit(X_rf, y_close)

    joblib.dump(rf_open, "models/rf_open.joblib")
    joblib.dump(rf_close, "models/rf_close.joblib")
    print("✅ Random Forest Models Saved")

    # --- Train LSTM on a Single Stock (Example: First Ticker) ---
    lstm_ticker = ticker_list[0]
    df_lstm = download_stock(lstm_ticker)
    scaler, X_train_lstm, y_train_lstm = prepare_lstm_data(df_lstm)

    print(f"🚀 Training LSTM on {lstm_ticker} data...")
    lstm_model = build_lstm_model((X_train_lstm.shape[1], 1))
    lstm_model.fit(X_train_lstm, y_train_lstm, epochs=30, batch_size=32, verbose=1)

    lstm_model.save("models/lstm_model.h5")
    joblib.dump(scaler, "models/lstm_scaler.joblib")
    print("✅ LSTM Model & Scaler Saved")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickers", type=str, default="AAPL,TSLA,MSFT,GOOGL,AMZN,SBUX,DIS,KO,META,NFLX",)
    args = parser.parse_args()
    ticker_list = [t.strip() for t in args.tickers.split(",")]
    train_models(ticker_list)
