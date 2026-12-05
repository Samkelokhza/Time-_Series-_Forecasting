"""
LSTM model: build, train, predict, forecast.
"""

import numpy as np
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

import config


def build_model(seq_length: int) -> Sequential:
    """Stacked LSTM for single-step-ahead regression."""
    model = Sequential([
        LSTM(config.LSTM_UNITS_1, return_sequences=True,
             input_shape=(seq_length, 1)),
        Dropout(config.DROPOUT),
        LSTM(config.LSTM_UNITS_2),
        Dropout(config.DROPOUT),
        Dense(config.DENSE_UNITS, activation="relu"),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model


def train(X_train, y_train):
    """Build, fit, and save the model. Returns (model, history)."""
    model = build_model(config.SEQ_LENGTH)
    model.summary()

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=config.PATIENCE,
        restore_best_weights=True,
        verbose=1,
    )

    history = model.fit(
        X_train, y_train,
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE,
        validation_split=config.VAL_SPLIT,
        callbacks=[early_stop],
        verbose=1,
    )

    model.save(config.MODEL_PATH)
    print(f"[model] Saved → {config.MODEL_PATH}")
    return model, history


def load_trained_model() -> Sequential:
    """Load a previously saved model."""
    return load_model(config.MODEL_PATH)


def forecast_future(model, scaler, last_sequence: np.ndarray,
                    n_steps: int = None) -> np.ndarray:
    """
    Recursive multi-step forecast.

    Args:
        last_sequence : scaled values of shape (SEQ_LENGTH, 1)
        n_steps       : how many future points to predict

    Returns:
        Array of shape (n_steps, 1) in ORIGINAL price units.
    """
    if n_steps is None:
        n_steps = config.FORECAST_STEPS

    preds = []
    seq = last_sequence.flatten().copy()

    for _ in range(n_steps):
        x = seq[-config.SEQ_LENGTH:].reshape(1, config.SEQ_LENGTH, 1)
        p = model.predict(x, verbose=0)[0, 0]
        preds.append(p)
        seq = np.append(seq, p)

    return scaler.inverse_transform(np.array(preds).reshape(-1, 1))
