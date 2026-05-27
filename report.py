import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import warnings
warnings.filterwarnings("ignore")

from config import *
from backtest import run_all_backtests
from metrics import compute_all_metrics, print_metrics

def plot_stock_report(result, metrics, save_path):
    ticker      = result["ticker"]
    predictions = result["predictions"]
    actuals     = result["actuals"]
    portfolio   = result["portfolio"]
    trades      = result["trades"]

    fig = plt.figure(figsize=(18, 14))
    fig.patch.set_facecolor("#0f0f0f")
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

    # ── TITLE ───────────────────────────────────────────
    fig.suptitle(f"🏦 {ticker} — Quant LSTM Analysis Report",
                 fontsize=18, fontweight="bold", color="white", y=0.98)

    style = {"facecolor": "#1e1e1e", "edgecolor": "#333"}

    # ── PLOT 1: Predicted vs Actual ──────────────────────
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.set_facecolor("#1e1e1e")
    ax1.plot(actuals,     label="Actual",    color="#00e5ff", linewidth=1.5)
    ax1.plot(predictions, label="Predicted", color="#ff6b6b",
             linewidth=1.5, linestyle="--")

    # Plot buy/sell markers
    if not trades.empty:
        buys  = trades[trades["action"] == "BUY"]
        sells = trades[trades["action"] == "SELL"]
        ax1.scatter(buys["day"],  buys["price"],
                    marker="^", color="#00ff88", s=80, zorder=5, label="Buy")
        ax1.scatter(sells["day"], sells["price"],
                    marker="v", color="#ff4444", s=80, zorder=5, label="Sell")

    ax1.set_title("Price Prediction + Trade Signals", color="white")
    ax1.set_xlabel("Days", color="#aaa")
    ax1.set_ylabel("Price (USD)", color="#aaa")
    ax1.legend(facecolor="#1e1e1e", labelcolor="white")
    ax1.tick_params(colors="#aaa")
    ax1.grid(True, alpha=0.15)
    for spine in ax1.spines.values():
        spine.set_edgecolor("#333")

    # ── PLOT 2: Portfolio Value ──────────────────────────
    ax2 = fig.add_subplot(gs[1, :2])
    ax2.set_facecolor("#1e1e1e")
    ax2.plot(portfolio.values, color="#00ff88", linewidth=2)
    ax2.axhline(INITIAL_CAPITAL, color="#aaa", linestyle="--",
                linewidth=1, label=f"Initial ${INITIAL_CAPITAL:,}")
    ax2.fill_between(range(len(portfolio)),
                     INITIAL_CAPITAL, portfolio.values,
                     where=(portfolio.values >= INITIAL_CAPITAL),
                     alpha=0.2, color="#00ff88")
    ax2.fill_between(range(len(portfolio)),
                     INITIAL_CAPITAL, portfolio.values,
                     where=(portfolio.values < INITIAL_CAPITAL),
                     alpha=0.2, color="#ff4444")
    ax2.set_title("Portfolio Value Over Time", color="white")
    ax2.set_xlabel("Days", color="#aaa")
    ax2.set_ylabel("Value (USD)", color="#aaa")
    ax2.legend(facecolor="#1e1e1e", labelcolor="white")
    ax2.tick_params(colors="#aaa")
    ax2.grid(True, alpha=0.15)
    for spine in ax2.spines.values():
        spine.set_edgecolor("#333")

    # ── PLOT 3: Error Distribution ───────────────────────
    ax3 = fig.add_subplot(gs[2, :2])
    ax3.set_facecolor("#1e1e1e")
    errors = predictions - actuals
    ax3.hist(errors, bins=40, color="#7c4dff", edgecolor="white",
             alpha=0.8)
    ax3.axvline(0,            color="white",   linewidth=1.5)
    ax3.axvline(errors.mean(), color="#ff6b6b", linestyle="--",
                label=f"Mean: ${errors.mean():.2f}")
    ax3.set_title("Prediction Error Distribution", color="white")
    ax3.set_xlabel("Error (USD)", color="#aaa")
    ax3.set_ylabel("Frequency",   color="#aaa")
    ax3.legend(facecolor="#1e1e1e", labelcolor="white")
    ax3.tick_params(colors="#aaa")
    ax3.grid(True, alpha=0.15)
    for spine in ax3.spines.values():
        spine.set_edgecolor("#333")

    # ── METRICS CARD ────────────────────────────────────
    ax4 = fig.add_subplot(gs[:, 2])
    ax4.set_facecolor("#1e1e1e")
    ax4.axis("off")
    for spine in ax4.spines.values():
        spine.set_edgecolor("#333")

    metric_lines = [
        ("PERFORMANCE",         "",                          "#00e5ff"),
        ("Total Return",        f"{metrics['Total Return %']:+.2f}%",  
         "#00ff88" if metrics["Total Return %"] > 0 else "#ff4444"),
        ("Buy & Hold",          f"{metrics['Buy & Hold %']:+.2f}%",
         "#00ff88" if metrics["Buy & Hold %"] > 0 else "#ff4444"),
        ("Final Value",         f"${metrics['Final Value $']:,.0f}",   "#fff"),
        ("",                    "",                          "#333"),
        ("RISK METRICS",        "",                          "#00e5ff"),
        ("Sharpe Ratio",        f"{metrics['Sharpe Ratio']:.3f}",      "#fff"),
        ("Max Drawdown",        f"{metrics['Max Drawdown %']:.2f}%",   "#ff6b6b"),
        ("Calmar Ratio",        f"{metrics['Calmar Ratio']:.3f}",      "#fff"),
        ("VaR (95%)",           f"{metrics['VaR 95% %']:.2f}%",        "#ff6b6b"),
        ("",                    "",                          "#333"),
        ("TRADING",             "",                          "#00e5ff"),
        ("Win Rate",            f"{metrics['Win Rate %']:.2f}%",       "#fff"),
        ("Profit Factor",       f"{metrics['Profit Factor']:.3f}",     "#fff"),
        ("Total Trades",        f"{metrics['Total Trades']}",          "#fff"),
    ]

    y_pos = 0.97
    for label, value, color in metric_lines:
        if label in ("PERFORMANCE", "RISK METRICS", "TRADING"):
            ax4.text(0.05, y_pos, label, transform=ax4.transAxes,
                     fontsize=10, fontweight="bold", color=color, va="top")
        elif label == "":
            pass
        else:
            ax4.text(0.05, y_pos, label, transform=ax4.transAxes,
                     fontsize=9, color="#aaa", va="top")
            ax4.text(0.95, y_pos, value, transform=ax4.transAxes,
                     fontsize=9, color=color, va="top", ha="right",
                     fontweight="bold")
        y_pos -= 0.065

    ax4.set_title("Metrics", color="white", pad=10)

    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor="#0f0f0f")
    plt.close()
    print(f"  ✅ Chart saved: {save_path}")

def plot_portfolio_comparison(all_results, all_metrics):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.patch.set_facecolor("#0f0f0f")
    fig.suptitle("🏦 Portfolio Comparison — All Stocks",
                 fontsize=16, fontweight="bold", color="white")

    tickers = [m["Ticker"]         for m in all_metrics]
    returns = [m["Total Return %"] for m in all_metrics]
    sharpes = [m["Sharpe Ratio"]   for m in all_metrics]
    colors  = ["#00ff88" if r > 0 else "#ff4444" for r in returns]

    # Bar chart — returns
    ax1 = axes[0]
    ax1.set_facecolor("#1e1e1e")
    bars = ax1.bar(tickers, returns, color=colors, edgecolor="white",
                   alpha=0.85)
    ax1.axhline(0, color="white", linewidth=0.8)
    ax1.set_title("Total Return % by Stock", color="white")
    ax1.set_ylabel("Return %", color="#aaa")
    ax1.tick_params(colors="#aaa")
    ax1.grid(True, alpha=0.15, axis="y")
    for spine in ax1.spines.values():
        spine.set_edgecolor("#333")
    for bar, val in zip(bars, returns):
        ax1.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.5,
                 f"{val:+.1f}%", ha="center", color="white",
                 fontsize=9, fontweight="bold")

    # Bar chart — Sharpe ratios
    ax2 = axes[1]
    ax2.set_facecolor("#1e1e1e")
    s_colors = ["#00e5ff" if s > 1 else "#ff6b6b" for s in sharpes]
    bars2 = ax2.bar(tickers, sharpes, color=s_colors,
                    edgecolor="white", alpha=0.85)
    ax2.axhline(1, color="#aaa", linestyle="--",
                linewidth=1, label="Sharpe = 1.0 (good)")
    ax2.axhline(2, color="#00ff88", linestyle="--",
                linewidth=1, label="Sharpe = 2.0 (great)")
    ax2.set_title("Sharpe Ratio by Stock", color="white")
    ax2.set_ylabel("Sharpe Ratio", color="#aaa")
    ax2.tick_params(colors="#aaa")
    ax2.legend(facecolor="#1e1e1e", labelcolor="white", fontsize=8)
    ax2.grid(True, alpha=0.15, axis="y")
    for spine in ax2.spines.values():
        spine.set_edgecolor("#333")
    for bar, val in zip(bars2, sharpes):
        ax2.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.02,
                 f"{val:.2f}", ha="center", color="white",
                 fontsize=9, fontweight="bold")

    plt.tight_layout()
    path = f"{OUTPUT_DIR}portfolio_comparison.png"
    plt.savefig(path, dpi=150, bbox_inches="tight",
                facecolor="#0f0f0f")
    plt.close()
    print(f"\n✅ Portfolio comparison saved: {path}")

def main():
    print("🏦 Quant LSTM — Full Report Generator")
    print("="*50)

    # Run all backtests
    all_results = run_all_backtests()

    # Compute metrics + generate charts
    all_metrics = []
    for ticker, result in all_results.items():
        metrics = compute_all_metrics(result)
        print_metrics(metrics)
        all_metrics.append(metrics)
        plot_stock_report(result, metrics,
                          f"{OUTPUT_DIR}{ticker}_report.png")

    # Portfolio comparison chart
    plot_portfolio_comparison(all_results, all_metrics)

    # Summary table
    df = pd.DataFrame(all_metrics)
    df.to_csv(f"{OUTPUT_DIR}portfolio_summary.csv", index=False)

    print("\n" + "="*50)
    print("📋 PORTFOLIO SUMMARY")
    print("="*50)
    print(df[["Ticker", "Total Return %", "Buy & Hold %",
              "Sharpe Ratio", "Max Drawdown %",
              "Win Rate %", "Final Value $"]].to_string(index=False))
    print("\n✅ All reports saved in outputs/ folder!")

if __name__ == "__main__":
    main()