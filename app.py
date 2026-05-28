import os
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
from tensorflow.keras.models import load_model
from utils import download_stock, prepare_rf_Xy, fetch_news_sentiment, format_money
from utils import feature_engineer
from apscheduler.schedulers.background import BackgroundScheduler
import atexit
import subprocess
from datetime import datetime
from dotenv import load_dotenv


app = Flask(__name__)
CORS(app)

# Model Paths
RF_OPEN_PATH = "models/rf_open.joblib"
RF_CLOSE_PATH = "models/rf_close.joblib"
LSTM_PATH = "models/lstm_model.h5"
LSTM_SCALER_PATH = "models/lstm_scaler.joblib"

# Load Models Initially
def load_all_models():
    global rf_open, rf_close, lstm_model, lstm_scaler
    if os.path.exists(RF_OPEN_PATH):
        rf_open = joblib.load(RF_OPEN_PATH)
    if os.path.exists(RF_CLOSE_PATH):
        rf_close = joblib.load(RF_CLOSE_PATH)
    if os.path.exists(LSTM_PATH):
        lstm_model = load_model(LSTM_PATH)
    if os.path.exists(LSTM_SCALER_PATH):
        lstm_scaler = joblib.load(LSTM_SCALER_PATH)

load_all_models()

# NEWS API KEY (Optional)
load_dotenv()
NEWSAPI_KEY = os.getenv("NEWSAPI_KEY")

# ✅ AUTOMATIC DAILY RETRAINING
def retrain_models():
    print(f"\n🔁 [{datetime.now()}] Retraining models with latest stock data...")
    try:
        # Train main ticker (you can add more companies here)
        subprocess.call(["python", "train.py", "--ticker", "AAPL"])
        load_all_models()  # Reload models after training
        print("✅ Models retrained successfully.")
    except Exception as e:
        print("❌ Error during retraining:", e)

# Scheduler runs retraining every 24 hours
scheduler = BackgroundScheduler()
scheduler.add_job(func=retrain_models, trigger="interval", hours=24)
scheduler.start()
atexit.register(lambda: scheduler.shutdown())


@app.route("/")
def home():
    return render_template("home.html")

@app.route("/predict_page")
def predict_page():
    return render_template("predict.html")

@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    Request JSON:
    { "ticker": "AAPL" }
    """
    data = request.get_json() or {}
    ticker = data.get("ticker", "AAPL").upper()
    try:
        df = download_stock(ticker, period="6mo", interval="1d")
    except Exception as e:
        return jsonify({"error": str(e)}), 400

    # Historical table (last 2 weeks)
    last_14 = df.tail(14)[['date','open','high','low','close','volume']].copy()
    last_14['date'] = last_14['date'].dt.strftime('%Y-%m-%d')
    
    # Reset index to avoid multi-index issues
    last_14 = last_14.reset_index(drop=True)
    hist_table = last_14.to_dict(orient='records')

    # Prepare RF prediction (next day open/close)
    X, y_open, y_close, dff = prepare_rf_Xy(df)
    if rf_open and rf_close:
        latest_features = dff[['open','high','low','close','volume','ma5','ma10','ma20','pct_change','vol_change']].iloc[-1].values.reshape(1,-1)
        pred_next_open = float(rf_open.predict(latest_features)[0])
        pred_next_close = float(rf_close.predict(latest_features)[0])
    else:
        pred_next_open = None
        pred_next_close = None

    # LSTM 7-day open prediction
    lstm_7 = []
    if lstm_model and lstm_scaler:
        seq_len = 60
        full_open = df['open'].values.reshape(-1,1).astype('float32')
        scaled = lstm_scaler.transform(full_open)
        # take last seq_len entries
        last_seq = scaled[-seq_len:].reshape(1,seq_len,1)
        sim = last_seq.copy()
        # iterative prediction for 7 steps
        for i in range(7):
            pred = lstm_model.predict(sim, verbose=0)[0][0]
            # append prediction
            lstm_7.append(float(lstm_scaler.inverse_transform([[pred]])[0][0]))
            # roll the sequence and append pred
            pred_scaled = np.array([[pred]])
            sim = np.concatenate([sim[:,1:,:], pred_scaled.reshape(1,1,1)], axis=1)
    else:
        lstm_7 = None

    # Comparison table sample - Yesterday closing of selected tickers
    compare_list = data.get("compare", ["AAPL","MSFT","TSLA"])
    compare_rows = []
    for t in compare_list:
        try:
            d = download_stock(t, period="2mo", interval="1d")
            if not d.empty:
                yesterday = d.tail(2).iloc[-2]  # second last row (yesterday)
                compare_rows.append({"company": t, "yclose": float(yesterday['close'].iloc[0] if hasattr(yesterday['close'], 'iloc') else yesterday['close'])})
        except Exception as ex:
            print(f"Error fetching {t}: {ex}")  # Debug print
            compare_rows.append({"company": t, "yclose": None})

    # News + sentiment
    try:
        news = fetch_news_sentiment(ticker, NEWSAPI_KEY, page_size=5) if NEWSAPI_KEY else []
        # Ensure news is JSON-serializable
        if news and isinstance(news, dict):
            news = convert_to_serializable(news)
    except Exception as ex:
        print(f"Error fetching news: {ex}")  # Debug print
        news = []

    response = {
        "ticker": ticker,
        "history": hist_table,
        "pred_next_open": pred_next_open,
        "pred_next_close": pred_next_close,
        "lstm_7_open": lstm_7,
        "compare": compare_rows,
        "news": news
    }
    
    # Convert any remaining non-serializable objects
    response = convert_to_serializable(response)
    
    return jsonify(response)


def convert_to_serializable(obj):
    """Convert non-JSON-serializable objects to serializable format"""
    if isinstance(obj, dict):
        # Convert tuple keys to strings
        return {str(k): convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_serializable(item) for item in obj]
    elif isinstance(obj, (np.integer, np.floating)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    else:
        return obj

@app.route("/api/companies/info", methods=["GET"])
def company_info():
    """Small info about given ticker from yfinance's Ticker.info (best effort)"""
    ticker = request.args.get("ticker","AAPL")
    try:
        import yfinance as yf
        t = yf.Ticker(ticker)
        info = t.info
        # Keep only a few fields
        short = {
            "longName": info.get("longName"),
            "sector": info.get("sector"),
            "industry": info.get("industry"),
            "website": info.get("website"),
            "summary": info.get("longBusinessSummary")[:500] if info.get("longBusinessSummary") else None
        }
    except Exception:
        short = {}
    return jsonify(short)

if __name__ == "__main__":
    app.run(debug=True, port=5000)
