from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).parent.parent
QLIB_DIR = ROOT_DIR / "qlib_data"
CSV_PATH = ROOT_DIR / "qlib_data.csv"

# ── Time horizons ─────────────────────────────────────────────────────────────
TRAIN_START = "2016-01-04"
TRAIN_END   = "2025-05-14"
VALID_START = "2025-05-15"
VALID_END   = "2026-05-15"

# ── Features ──────────────────────────────────────────────────────────────────
FEATURE_COLS = ["open", "high", "low", "close", "pre_close",
                "change", "pct_chg", "vol", "amount", "vwap"]  # raw columns in qlib_data.csv
LOOKBACK     = 20   # past trading days fed as the LSTM input sequence
N_FEAT       = 6    # features per time step (must match _make_features in train.py)

# ── LSTM architecture ─────────────────────────────────────────────────────────
HIDDEN_SIZE  = 64
NUM_LAYERS   = 2
DROPOUT      = 0.1

# ── Training ──────────────────────────────────────────────────────────────────
LR           = 1e-3
BATCH_SIZE   = 2000
N_EPOCHS     = 100
EARLY_STOP   = 20
LOSS         = "mse"
SEED         = 42
GPU          = 0    # -1 to force CPU

# ── Backtest strategy ─────────────────────────────────────────────────────────
TOPK         = 50   # long top-K stocks by predicted score each day
N_DROP       = 5    # max positions replaced per rebalance
