"""
Central configuration for the LSTM forecasting project.
Change values here — no need to edit other files.
"""

# ─── Data ─────────────────────────────────────────────────────
TICKER      = "AAPL"
START_DATE  = "2018-01-01"
END_DATE    = "2024-01-01"
DATA_PATH   = "data/aapl.csv"

# ─── Preprocessing ────────────────────────────────────────────
SEQ_LENGTH  = 60        # look-back window (timesteps)
TEST_RATIO  = 0.2       # 80% train / 20% test

# ─── Model ────────────────────────────────────────────────────
LSTM_UNITS_1 = 50
LSTM_UNITS_2 = 50
DROPOUT      = 0.2
DENSE_UNITS  = 25

# ─── Training ─────────────────────────────────────────────────
EPOCHS        = 50
BATCH_SIZE    = 32
VAL_SPLIT     = 0.1
PATIENCE      = 10

# ─── Paths ────────────────────────────────────────────────────
MODEL_PATH    = "models/lstm.keras"
SCALER_PATH   = "models/scaler.pkl"
OUTPUT_DIR    = "outputs"

# ─── Forecasting ──────────────────────────────────────────────
FORECAST_STEPS = 30     # how many days ahead to predict
