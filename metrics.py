import numpy as np
import pandas as pd

def sharpe_ratio(portfolio_series, risk_free_rate=0.05):
    """
    Sharpe Ratio — return per unit of risk
    > 1.0 = good | > 2.0 = great | > 3.0 = exceptional
    Risk free rate = 5% (US Treasury rate)
    """
    returns = portfolio_series.pct_change().dropna()
    excess  = returns - risk_free_rate / 252  # daily risk free rate
    if returns.std() == 0:
        return 0
    return np.sqrt(252) * excess.mean() / excess.std()

def max_drawdown(portfolio_series):
    """
    Max Drawdown — worst peak to trough loss
    e.g. -20% means portfolio dropped 20% from its peak at worst point
    """
    rolling_max = portfolio_series.cummax()
    drawdown    = (portfolio_series - rolling_max) / rolling_max
    return drawdown.min() * 100

def win_rate(trades_df):
    """
    Win Rate — % of trades that were profitable
    """
    if trades_df.empty or len(trades_df) < 2:
        return 0
    buys  = trades_df[trades_df["action"] == "BUY"]["price"].values
    sells = trades_df[trades_df["action"] == "SELL"]["price"].values
    n     = min(len(buys), len(sells))
    if n == 0:
        return 0
    wins  = sum(sells[:n] > buys[:n])
    return wins / n * 100

def profit_factor(trades_df):
    """
    Profit Factor — gross profit / gross loss
    > 1.0 = profitable | > 2.0 = strong strategy
    """
    if trades_df.empty or len(trades_df) < 2:
        return 0
    buys  = trades_df[trades_df["action"] == "BUY"]["price"].values
    sells = trades_df[trades_df["action"] == "SELL"]["price"].values
    n     = min(len(buys), len(sells))
    if n == 0:
        return 0
    pnls         = (sells[:n] - buys[:n])
    gross_profit = pnls[pnls > 0].sum()
    gross_loss   = abs(pnls[pnls < 0].sum())
    if gross_loss == 0:
        return float("inf")
    return gross_profit / gross_loss

def calmar_ratio(total_return, portfolio_series):
    """
    Calmar Ratio — return / max drawdown
    Higher = better risk adjusted return
    """
    md = abs(max_drawdown(portfolio_series))
    if md == 0:
        return 0
    return total_return / md

def value_at_risk(portfolio_series, confidence=0.95):
    """
    VaR — maximum expected loss at given confidence level
    e.g. VaR 95% = -2% means 95% of days loss won't exceed 2%
    """
    returns = portfolio_series.pct_change().dropna()
    return np.percentile(returns, (1 - confidence) * 100) * 100

def compute_all_metrics(result):
    ticker    = result["ticker"]
    portfolio = result["portfolio"]
    trades    = result["trades"]
    total_ret = result["total_return"]

    metrics = {
        "Ticker"          : ticker,
        "Total Return %"  : round(total_ret, 2),
        "Buy & Hold %"    : round(result["buy_hold"], 2),
        "Sharpe Ratio"    : round(sharpe_ratio(portfolio), 3),
        "Max Drawdown %"  : round(max_drawdown(portfolio), 2),
        "Win Rate %"      : round(win_rate(trades), 2),
        "Profit Factor"   : round(profit_factor(trades), 3),
        "Calmar Ratio"    : round(calmar_ratio(total_ret, portfolio), 3),
        "VaR 95% %"       : round(value_at_risk(portfolio), 2),
        "Total Trades"    : len(trades),
        "Final Value $"   : round(result["final_value"], 2),
    }

    return metrics

def print_metrics(metrics):
    print(f"\n{'='*50}")
    print(f"  📊 {metrics['Ticker']} Performance Metrics")
    print(f"{'='*50}")
    print(f"  Total Return    : {metrics['Total Return %']:+.2f}%")
    print(f"  Buy & Hold      : {metrics['Buy & Hold %']:+.2f}%")
    print(f"  Sharpe Ratio    : {metrics['Sharpe Ratio']:.3f}")
    print(f"  Max Drawdown    : {metrics['Max Drawdown %']:.2f}%")
    print(f"  Win Rate        : {metrics['Win Rate %']:.2f}%")
    print(f"  Profit Factor   : {metrics['Profit Factor']:.3f}")
    print(f"  Calmar Ratio    : {metrics['Calmar Ratio']:.3f}")
    print(f"  VaR (95%)       : {metrics['VaR 95% %']:.2f}%")
    print(f"  Total Trades    : {metrics['Total Trades']}")
    print(f"  Final Value     : ${metrics['Final Value $']:,.2f}")