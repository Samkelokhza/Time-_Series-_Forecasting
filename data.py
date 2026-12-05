"""
Data loading + preprocessing.

Responsibilities:
  - Download stock data (cached to CSV)
  - Split into train/test BEFORE scaling (avoid leakage)
  - Fit scaler on train only
  - Convert time series into LSTM sequence windows
"""

import os
import pickle
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler

import config


def load_data() -> pd.DataFrame:
    """Download (or load cached) stock data."""
    if os.path.exists(config.DATA_PATH):
        print(f"[data] Loading cached data from {config.DATA_PATH}")
        df = pd.read_csv(config.DATA_PATH, index_col=0, parse_dates=True)
        # yfinance sometimes saves MultiIndex columns — flatten if needed
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
    else:
        print(f"[data] Downloading {config.TICKER} from {config.START_DATE} to {config.END_DATE}")
        os.makedirs(os.path.dirname(config.DATA_PATH), exist_ok=True)
        df = yf.download(
            config.TICKER,
            start=config.START_DATE,
            end=config.END_DATE,
            auto_adjust=True,
            progress=False,
        )
        df.to_csv(config.DATA_PATH)

    df = df[["Close"]].dropna()
    print(f"[data] Loaded {len(df)} rows")
    return df


def create_sequences(data: np.ndarray, seq_length: int):
    """
    Convert a 1-D series into supervised (X, y) pairs.

    Example with seq_length=3:
        [100, 102, 101] → 105
        [102, 101, 105] → 107
    """
    X, y = [], []
    for i in range(seq_length, len(data)):
        X.append(data[i - seq_length:i, 0])
        y.append(data[i, 0])
    return np.array(X), np.array(y)


def prepare_data():
    """
    Full preprocessing pipeline.

    Returns:
        X_train, y_train, X_test, y_test : np.ndarray
        scaler   : fitted MinMaxScaler
        df       : raw DataFrame (for plotting dates)
        train_size : int (index where test split begins)
    """
    df = load_data()
    values = df["Close"].values.reshape(-1, 1)

    # ── Split BEFORE scaling to prevent data leakage ──
    train_size = int(len(values) * (1 - config.TEST_RATIO))
    train_raw = values[:train_size]
    # Overlap test start with last SEQ_LENGTH train values for context
    test_raw = values[train_size - config.SEQ_LENGTH:]

    scaler = MinMaxScaler(feature_range=(0, 1))
    train_scaled = scaler.fit_transform(train_raw)
    test_scaled = scaler.transform(test_raw)

    # Save scaler — the model is useless without it
    os.makedirs(os.path.dirname(config.SCALER_PATH), exist_ok=True)
    with open(config.SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    print(f"[data] Scaler saved → {config.SCALER_PATH}")

    X_train, y_train = create_sequences(train_scaled, config.SEQ_LENGTH)
    X_test, y_test = create_sequences(test_scaled, config.SEQ_LENGTH)

    # Reshape for LSTM: [samples, timesteps, features]
    X_train = X_train.reshape(-1, config.SEQ_LENGTH, 1)
    X_test = X_test.reshape(-1, config.SEQ_LENGTH, 1)

    print(f"[data] X_train: {X_train.shape} | y_train: {y_train.shape}")
    print(f"[data] X_test:  {X_test.shape}  | y_test:  {y_test.shape}")

    return X_train, y_train, X_test, y_test, scaler, df, train_size
