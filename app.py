from flask import Flask, request, jsonify
import os
from utils.data_utils import fetch_stock_data, compute_moving_averages
from utils.model_utils import load_or_train_model, predict_future

app = Flask(__name__)

os.makedirs("models", exist_ok=True)
os.makedirs("scalers", exist_ok=True)


@app.route("/")
def home():
    return jsonify({"message": "Welcome to Stock Forecast API 🚀"})


@app.route("/train", methods=["POST"])
def train_stock():
    data = request.get_json()
    symbol = data.get("symbol", "").upper()
    if not symbol:
        return jsonify({"error": "Stock symbol required"}), 400

    try:
        model, scaler, meta = load_or_train_model(symbol, retrain=True)
        return jsonify({"status": "training_complete", "symbol": symbol, "trained_until": meta["trained_until"]})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/predict", methods=["GET"])
def predict_stock():
    symbol = request.args.get("symbol", "").upper()
    days = int(request.args.get("days", 7))
    if not symbol:
        return jsonify({"error": "symbol parameter required"}), 400

    try:
        model, scaler, meta = load_or_train_model(symbol)
        preds = predict_future(model, scaler, symbol, days)
        return jsonify({
            "symbol": symbol,
            "days_requested": days,
            "forecast": preds.tolist(),
            "trained_until": meta["trained_until"]
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/historical", methods=["GET"])
def historical_data():
    symbol = request.args.get("symbol", "").upper()
    period = request.args.get("period", "6mo")
    if not symbol:
        return jsonify({"error": "symbol parameter required"}), 400

    try:
        df = fetch_stock_data(symbol, period)
        df = compute_moving_averages(df)
        return df.to_json(orient="records", date_format="iso")
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(debug=True)
