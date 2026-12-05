"""
Run the full pipeline:
  1. Load + preprocess data
  2. Train LSTM
  3. Evaluate on test set
  4. Plot predictions vs actuals
  5. Forecast next N days
  6. Plot forecast
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error

import config
import data
import model


def plot_training_history(history):
    plt.figure(figsize=(10, 4))
    plt.plot(history.history["loss"], label="Train loss")
    plt.plot(history.history["val_loss"], label="Val loss")
    plt.title("Training vs Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(config.OUTPUT_DIR, "training_loss.png"),
                dpi=100, bbox_inches="tight")
    plt.close()


def plot_predictions(df, train_size, y_true, y_pred):
    test_dates = df.index[train_size:]

    plt.figure(figsize=(13, 5))
    plt.plot(test_dates, y_true, label="Actual", color="green", linewidth=1.5)
    plt.plot(test_dates, y_pred, label="Predicted", color="red",
             linestyle="--", linewidth=1.5)
    plt.title(f"{config.TICKER} — Actual vs Predicted")
    plt.xlabel("Date")
    plt.ylabel("Price (USD)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(config.OUTPUT_DIR, "predictions.png"),
                dpi=100, bbox_inches="tight")
    plt.close()


def plot_forecast(df, future_prices):
    n_hist = 90
    hist_dates = df.index[-n_hist:]
    hist_prices = df["Close"].values[-n_hist:]

    # Business-day future dates
    future_dates = pd.date_range(
        df.index[-1] + pd.Timedelta(days=1),
        periods=len(future_prices),
        freq="B",
    )

    plt.figure(figsize=(13, 5))
    plt.plot(hist_dates, hist_prices, label="Historical", color="blue")
    plt.plot(future_dates, future_prices, label="Forecast",
             color="red", linestyle="--", linewidth=1.5)
    plt.title(f"{config.TICKER} — {config.FORECAST_STEPS}-Day Forecast")
    plt.xlabel("Date")
    plt.ylabel("Price (USD)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.savefig(os.path.join(config.OUTPUT_DIR, "forecast.png"),
                dpi=100, bbox_inches="tight")
    plt.close()


def main():
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(config.MODEL_PATH), exist_ok=True)

    # ─── 1. Preprocess ───
    print("\n=== Step 1: Preparing data ===")
    X_train, y_train, X_test, y_test, scaler, df, train_size = data.prepare_data()

    # ─── 2. Train ───
    print("\n=== Step 2: Training model ===")
    trained_model, history = model.train(X_train, y_train)

    # ─── 3. Evaluate ───
    print("\n=== Step 3: Evaluating ===")
    y_pred_scaled = trained_model.predict(X_test, verbose=0)
    y_pred = scaler.inverse_transform(y_pred_scaled)
    y_true = scaler.inverse_transform(y_test.reshape(-1, 1))

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

    print(f"\n📊 Test-set Metrics")
    print(f"   RMSE : ${rmse:.2f}")
    print(f"   MAE  : ${mae:.2f}")
    print(f"   MAPE : {mape:.2f}%")

    # ─── 4. Plot predictions ───
    plot_training_history(history)
    plot_predictions(df, train_size, y_true, y_pred)
    print(f"[main] Saved training_loss.png and predictions.png")

    # ─── 5. Future forecast ───
    print(f"\n=== Step 5: Forecasting {config.FORECAST_STEPS} days ahead ===")
    last_seq_raw = df["Close"].values[-config.SEQ_LENGTH:].reshape(-1, 1)
    last_seq_scaled = scaler.transform(last_seq_raw)

    future_prices = model.forecast_future(
        trained_model, scaler, last_seq_scaled,
        n_steps=config.FORECAST_STEPS,
    )

    plot_forecast(df, future_prices)
    print(f"[main] Saved forecast.png")

    print("\n✅ Done. Check the outputs/ folder for charts.\n")


if __name__ == "__main__":
    main()
