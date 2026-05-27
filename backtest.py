import numpy as np
import pandas as pd
import torch
import pickle
from config import *
from model import QuantLSTM
from features import get_feature_columns

def load_model(ticker):
    X_test = np.load(f"{DATA_DIR}{ticker}_X_test.npy")
    input_size = X_test.shape[2]
    model = QuantLSTM(input_size=input_size,
                      hidden_size=HIDDEN_SIZE,
                      num_layers=NUM_LAYERS,
                      dropout=DROPOUT)
    model.load_state_dict(torch.load(f"{MODEL_DIR}{ticker}_model.pth",
                                     weights_only=True))
    model.eval()
    return model

def get_predictions(ticker):
    model = load_model(ticker)
    X_test = np.load(f"{DATA_DIR}{ticker}_X_test.npy")
    y_test = np.load(f"{DATA_DIR}{ticker}_y_test.npy")

    # Load return scaler
    with open(f"{DATA_DIR}{ticker}_close_scaler.pkl", "rb") as f:
        return_scaler = pickle.load(f)

    # Load actual close prices for reconstruction
    close_prices = np.load(f"{DATA_DIR}{ticker}_close_prices.npy")

    X_tensor = torch.tensor(X_test, dtype=torch.float32)
    with torch.no_grad():
        preds_scaled = model(X_tensor).numpy()

    # Inverse transform returns
    pred_returns = return_scaler.inverse_transform(preds_scaled).flatten()
    actual_returns = return_scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

    # Reconstruct prices from returns
    # Test set starts at index: total - len(y_test)
    start_idx = len(close_prices) - len(pred_returns) - 1
    start_price = close_prices[start_idx]

    predictions = [start_price]
    actuals     = [start_price]

    for i in range(len(pred_returns)):
        predictions.append(predictions[-1] * (1 + pred_returns[i]))
        actuals.append(actuals[-1] * (1 + actual_returns[i]))

    predictions = np.array(predictions[1:])
    actuals     = np.array(actuals[1:])

    return predictions, actuals

def backtest(ticker):
    print(f"\nBacktesting {ticker}...")
    predictions, actuals = get_predictions(ticker)

    capital   = INITIAL_CAPITAL
    cash      = capital
    shares    = 0
    buy_price = 0
    trades    = []
    portfolio = []

    for i in range(1, len(predictions)):
        current_price    = actuals[i]
        predicted_next   = predictions[i]
        prev_price       = actuals[i - 1]

        predicted_return = (predicted_next - prev_price) / prev_price
        actual_return    = (current_price - prev_price) / prev_price
        portfolio_value  = cash + shares * current_price

        # Buy signal
        if predicted_return > BUY_THRESHOLD and shares == 0 and cash > 0:
            position_cash = cash * POSITION_SIZE
            shares_to_buy = int(position_cash / current_price)
            if shares_to_buy > 0:
                shares    += shares_to_buy
                cash      -= shares_to_buy * current_price
                buy_price  = current_price
                trades.append({
                    "day"      : i,
                    "action"   : "BUY",
                    "price"    : current_price,
                    "shares"   : shares_to_buy,
                    "portfolio": portfolio_value
                })

        # Sell signal or stop loss
        elif shares > 0:
            stop_loss_hit = (current_price - buy_price) / buy_price < -STOP_LOSS
            sell_signal   = predicted_return < SELL_THRESHOLD

            if sell_signal or stop_loss_hit:
                cash += shares * current_price
                trades.append({
                    "day"      : i,
                    "action"   : "SELL",
                    "price"    : current_price,
                    "shares"   : shares,
                    "portfolio": cash,
                    "stop_loss": stop_loss_hit
                })
                shares    = 0
                buy_price = 0

        portfolio.append(cash + shares * current_price)

    # Close any open position
    if shares > 0:
        cash += shares * actuals[-1]
        portfolio[-1] = cash

    trades_df    = pd.DataFrame(trades)
    portfolio_df = pd.Series(portfolio)

    final_value  = cash
    total_return = (final_value - capital) / capital * 100
    buy_hold     = (actuals[-1] - actuals[0]) / actuals[0] * 100

    print(f"  Starting Capital : ${capital:,.2f}")
    print(f"  Final Value      : ${final_value:,.2f}")
    print(f"  Strategy Return  : {total_return:+.2f}%")
    print(f"  Buy & Hold       : {buy_hold:+.2f}%")
    print(f"  Total Trades     : {len(trades_df)}")

    return {
        "ticker"      : ticker,
        "predictions" : predictions,
        "actuals"     : actuals,
        "portfolio"   : portfolio_df,
        "trades"      : trades_df,
        "final_value" : final_value,
        "total_return": total_return,
        "buy_hold"    : buy_hold,
        "capital"     : capital
    }

def run_all_backtests():
    print("💰 Running Backtests on All Stocks...")
    results = {}
    for ticker in TICKERS:
        try:
            results[ticker] = backtest(ticker)
        except Exception as e:
            print(f"  ⚠️ {ticker} failed: {e}")
    return results

if __name__ == "__main__":
    run_all_backtests()