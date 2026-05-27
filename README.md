🏦 Quant LSTM Trading System

A full-stack quantitative trading system built with attention-based LSTM neural networks, backtesting engine, and a React web dashboard. Trained on 14 years of real market data across 7 assets using 21 technical indicators.

---

🚀 Live Architecture

```
stock_portal  (React Frontend)
      ↕  REST API
quant_deploy  (Flask Backend)
      ↕
LSTM Models   (PyTorch — 7 stocks, 21 features, Attention Mechanism)
```

---

📊 Backtest Results (2010–2024)

| Ticker | Strategy Return | Buy & Hold | Sharpe Ratio | Max Drawdown | Win Rate | Final Value |
|--------|----------------|------------|--------------|--------------|----------|-------------|
| AAPL   | +10.30%        | +17.14%    | 0.081        | -16.81%      | 16.67%   | $110,302    |
| MSFT   | +14.01%        | +26.24%    | 0.191        | -20.43%      | 14.29%   | $114,012    |
| GOOGL  | +8.43%         | +3.38%     | 0.048        | -24.14%      | 11.11%   | $108,434    |
| SPY    | +5.07%         | +8.55%     | -0.196       | -11.65%      | 0.00%    | $105,067    |
| XOM    | +0.95%         | +47.03%    | -4.027       | -0.51%       | 100.00%  | $100,947    |
| JNJ    | +7.79%         | -0.50%     | -0.100       | -8.98%       | 71.43%   | $107,791    |
| JPM    | +15.28%        | +20.61%    | 0.244        | -17.32%      | 14.29%   | $115,279    |

> Starting capital: $100,000 per asset. Strategy notable highlights — GOOGL beat buy & hold by +5%, JNJ returned +7.79% vs buy & hold of -0.50%, JPM best overall return at +15.28%.

---

🧠 Model Architecture

- **3-layer Attention LSTM** (PyTorch)
- **21 input features** per timestep:
  - Trend: MACD, EMA-20, EMA-50, SMA-200
  - Momentum: RSI, Stochastic Oscillator
  - Volatility: Bollinger Bands, ATR
  - Volume: OBV
  - Price: Log returns, HL spread, Price vs EMA
- **60-day lookback window** → predicts next day close
- **Attention mechanism** — learns which days in the window matter most
- **Training**: AdamW optimizer, HuberLoss, early stopping, gradient clipping, LR scheduler

---

⚙️ Tech Stack

| Layer | Technology |
|-------|-----------|
| ML Framework | PyTorch |
| Data | yfinance (Yahoo Finance) |
| Indicators | ta (Technical Analysis library) |
| Backend API | Flask |
| Frontend | React |
| Data Processing | NumPy, Pandas, Scikit-learn |
| Visualization | Matplotlib |

---

📈 Key Features

- **Multi-asset LSTM** — trains a separate model per stock
- **Attention mechanism** — focuses on the most relevant timesteps
- **Backtesting engine** — simulates real buy/sell trades with:
  - Position sizing (10% of capital per trade)
  - Stop loss (5% threshold)
  - Buy/sell signals based on predicted return thresholds
- **Quant metrics** — Sharpe Ratio, Max Drawdown, VaR (95%), Calmar Ratio, Profit Factor, Win Rate
- **Flask REST API** — serves predictions to the React frontend
- **React Dashboard** — live stock prediction interface

---

🗂️ Project Structure

```
quant_deploy/
├── app.py           → Flask REST API
├── config.py        → Model + trading configuration
├── features.py      → 21 technical indicator generation
├── model.py         → Attention LSTM architecture
├── train.py         → Training pipeline (all 7 stocks)
├── backtest.py      → Trading strategy simulation
├── metrics.py       → Sharpe, VaR, Drawdown, Win Rate
├── report.py        → Full report + chart generation
├── templates/       → Flask HTML templates
├── static/          → Static assets
├── models/          → Saved .pth model files
└── data/            → Processed CSVs + scalers

stock_portal/
├── src/             → React components
└── public/          → Static frontend assets
```

---

🛠️ How to Run

Backend (Flask)

```bash
cd quant_deploy
python -m venv venv
venv\Scripts\activate
pip install torch numpy pandas matplotlib scikit-learn yfinance ta flask
python train.py       # trains all 7 models (~15 mins)
python report.py      # generates backtest reports
python app.py         # starts Flask API
```

Frontend (React)

```bash
cd stock_portal
npm install
npm start
```

---

📉 Risk Metrics Explained

| Metric | What it means |
|--------|--------------|
| **Sharpe Ratio** | Return per unit of risk. >1 good, >2 great |
| **Max Drawdown** | Worst peak-to-trough loss during the period |
| **VaR 95%** | On 95% of days, loss won't exceed this % |
| **Calmar Ratio** | Return divided by max drawdown |
| **Profit Factor** | Gross profit ÷ gross loss. >1.5 is solid |
| **Win Rate** | % of trades that were profitable |

---

👨‍💻 Author

**Aditya Niranjan**
- GitHub: [@AdityaNiranjan07](https://github.com/AdityaNiranjan07)

---

📄 License

MIT License
