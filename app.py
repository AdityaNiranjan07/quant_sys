from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
import numpy as np
import torch
import pickle
import json
from model import QuantLSTM
from config import HIDDEN_SIZE, NUM_LAYERS, DROPOUT, SEQ_LEN

app = Flask(__name__)
CORS(app)

MODEL_DIR = "models/"
DATA_DIR  = "data/"

TICKERS = ["AAPL", "MSFT", "GOOGL", "SPY", "XOM", "JNJ", "JPM"]

def get_predictions(ticker):
    # Load model
    X_test = np.load(f"{DATA_DIR}{ticker}_X_test.npy")
    input_size = X_test.shape[2]
    model = QuantLSTM(input_size=input_size,
                      hidden_size=HIDDEN_SIZE,
                      num_layers=NUM_LAYERS,
                      dropout=DROPOUT)
    model.load_state_dict(torch.load(f"{MODEL_DIR}{ticker}_model.pth",
                                     weights_only=True))
    model.eval()

    y_test = np.load(f"{DATA_DIR}{ticker}_y_test.npy")

    with open(f"{DATA_DIR}{ticker}_close_scaler.pkl", "rb") as f:
        return_scaler = pickle.load(f)

    close_prices = np.load(f"{DATA_DIR}{ticker}_close_prices.npy")

    X_tensor = torch.tensor(X_test, dtype=torch.float32)
    with torch.no_grad():
        preds_scaled = model(X_tensor).numpy()

    pred_returns   = return_scaler.inverse_transform(preds_scaled).flatten()
    actual_returns = return_scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

    start_idx   = len(close_prices) - len(pred_returns) - 1
    start_price = close_prices[start_idx]

    predictions = [start_price]
    actuals     = [start_price]

    for i in range(len(pred_returns)):
        predictions.append(predictions[-1] * (1 + pred_returns[i]))
        actuals.append(actuals[-1] * (1 + actual_returns[i]))

    return np.array(predictions[1:]), np.array(actuals[1:])

def compute_metrics(predictions, actuals):
    import pandas as pd

    # Simple portfolio simulation
    capital = 100000
    cash    = capital
    shares  = 0
    buy_price = 0
    portfolio = []
    trades  = []

    for i in range(1, len(predictions)):
        current_price  = actuals[i]
        predicted_next = predictions[i]
        prev_price     = actuals[i - 1]
        pred_return    = (predicted_next - prev_price) / prev_price

        if pred_return > 0.005 and shares == 0 and cash > 0:
            shares_to_buy = int((cash * 0.5) / current_price)
            if shares_to_buy > 0:
                shares    += shares_to_buy
                cash      -= shares_to_buy * current_price
                buy_price  = current_price
                trades.append({"action": "BUY", "price": current_price})

        elif shares > 0:
            stop_loss = (current_price - buy_price) / buy_price < -0.05
            sell_sig  = pred_return < -0.005
            if sell_sig or stop_loss:
                cash   += shares * current_price
                trades.append({"action": "SELL", "price": current_price})
                shares  = 0
                buy_price = 0

        portfolio.append(cash + shares * current_price)

    if shares > 0:
        cash += shares * actuals[-1]
        portfolio[-1] = cash

    portfolio_s  = pd.Series(portfolio)
    total_return = (cash - capital) / capital * 100
    buy_hold     = (actuals[-1] - actuals[0]) / actuals[0] * 100

    returns      = portfolio_s.pct_change().dropna()
    excess       = returns - 0.05 / 252
    sharpe       = float(np.sqrt(252) * excess.mean() / excess.std()) if returns.std() > 0 else 0

    rolling_max  = portfolio_s.cummax()
    drawdown     = (portfolio_s - rolling_max) / rolling_max
    max_dd       = float(drawdown.min() * 100)

    var_95       = float(np.percentile(returns, 5) * 100)

    buys  = [t["price"] for t in trades if t["action"] == "BUY"]
    sells = [t["price"] for t in trades if t["action"] == "SELL"]
    n     = min(len(buys), len(sells))
    win_rate = float(sum(s > b for s, b in zip(sells[:n], buys[:n])) / n * 100) if n > 0 else 0

    return {
        "total_return" : round(total_return, 2),
        "buy_hold"     : round(buy_hold, 2),
        "sharpe"       : round(sharpe, 3),
        "max_drawdown" : round(max_dd, 2),
        "var_95"       : round(var_95, 2),
        "win_rate"     : round(win_rate, 2),
        "total_trades" : len(trades),
        "final_value"  : round(cash, 2),
        "portfolio"    : [round(v, 2) for v in portfolio],
    }

@app.route("/")
def index():
    return render_template("index.html", tickers=TICKERS)

@app.route("/predict", methods=["POST"])
def predict():
    data   = request.get_json()
    ticker = data.get("ticker", "AAPL").upper()

    if ticker not in TICKERS:
        return jsonify({"error": f"{ticker} not in supported tickers: {TICKERS}"}), 400

    try:
        predictions, actuals = get_predictions(ticker)
        metrics = compute_metrics(predictions, actuals)

        return jsonify({
            "ticker"     : ticker,
            "predictions": [round(float(p), 2) for p in predictions[:100]],
            "actuals"    : [round(float(a), 2) for a in actuals[:100]],
            "metrics"    : metrics,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, port=5000)