# ── TICKERS ─────────────────────────────────────────────
TICKERS = ["AAPL", "MSFT", "GOOGL", "SPY", "XOM", "JNJ", "JPM"]

# ── DATE RANGE ──────────────────────────────────────────
START_DATE = "2010-01-01"
END_DATE   = "2024-01-01"

# ── MODEL CONFIG ────────────────────────────────────────
SEQ_LEN      = 60
HIDDEN_SIZE  = 128
NUM_LAYERS   = 2
DROPOUT      = 0.2
EPOCHS       = 300
BATCH_SIZE   = 32
LR           = 0.001
# ── TRADING CONFIG ───────────────────────────────────────
INITIAL_CAPITAL = 100000
BUY_THRESHOLD   = 0.005
SELL_THRESHOLD  = -0.005
STOP_LOSS       = 0.05
POSITION_SIZE   = 0.5

# ── PATHS ────────────────────────────────────────────────
MODEL_DIR  = "models/"
DATA_DIR   = "data/"
OUTPUT_DIR = "outputs/"