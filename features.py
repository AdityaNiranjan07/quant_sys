import pandas as pd
import numpy as np
from ta.trend import MACD, EMAIndicator, SMAIndicator
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.volatility import BollingerBands, AverageTrueRange
from ta.volume import OnBalanceVolumeIndicator
def add_features(df):
    close = df["Close"]
    high  = df["High"]
    low   = df["Low"]
    volume = df["Volume"]

    # ── TREND INDICATORS ────────────────────────────────
    # MACD — momentum trend indicator
    macd = MACD(close)
    df["macd"]        = macd.macd()
    df["macd_signal"] = macd.macd_signal()
    df["macd_diff"]   = macd.macd_diff()

    # Moving Averages
    df["ema_20"]  = EMAIndicator(close, window=20).ema_indicator()
    df["ema_50"]  = EMAIndicator(close, window=50).ema_indicator()
    df["sma_200"] = SMAIndicator(close, window=200).sma_indicator()

    # ── MOMENTUM INDICATORS ──────────────────────────────
    # RSI — overbought/oversold signal (>70 overbought, <30 oversold)
    df["rsi"] = RSIIndicator(close, window=14).rsi()

    # Stochastic Oscillator
    stoch = StochasticOscillator(high, low, close)
    df["stoch_k"] = stoch.stoch()
    df["stoch_d"] = stoch.stoch_signal()

    # ── VOLATILITY INDICATORS ────────────────────────────
    # Bollinger Bands — price channel
    bb = BollingerBands(close, window=20)
    df["bb_upper"] = bb.bollinger_hband()
    df["bb_lower"] = bb.bollinger_lband()
    df["bb_mid"]   = bb.bollinger_mavg()
    df["bb_width"] = bb.bollinger_wband()

    # ATR — Average True Range (volatility measure)
    df["atr"] = AverageTrueRange(high, low, close).average_true_range()

    # ── VOLUME INDICATORS ────────────────────────────────
    # OBV — On Balance Volume (buying/selling pressure)
    df["obv"] = OnBalanceVolumeIndicator(close, volume).on_balance_volume()

    # ── PRICE FEATURES ───────────────────────────────────
    df["returns"]       = close.pct_change()           # daily return %
    df["log_returns"]   = np.log(close / close.shift(1))  # log returns
    df["hl_spread"]     = (high - low) / close         # high-low spread
    df["price_vs_ema20"]= (close - df["ema_20"]) / df["ema_20"]  # price vs EMA

    # Drop NaN rows created by indicators
    df.dropna(inplace=True)

    return df

def get_feature_columns():
    return [
        "Close", "Volume",
        "macd", "macd_signal", "macd_diff",
        "ema_20", "ema_50", "sma_200",
        "rsi", "stoch_k", "stoch_d",
        "bb_upper", "bb_lower", "bb_mid", "bb_width",
        "atr", "obv",
        "returns", "log_returns", "hl_spread", "price_vs_ema20"
    ]