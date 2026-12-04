#  LSTM Time Series Forecasting

A minimal, end-to-end project that forecasts stock prices (or any sequential data) using an LSTM neural network. Built to demonstrate the complete pipeline: **data collection → sequence preprocessing → model training → evaluation → visualization → multi-step forecasting**.

---

## Project Goal

Predict future values of a time series (default: Apple stock closing price) using an LSTM sequence model. Learn the essential concepts of time series forecasting:

- **Sequence preprocessing** — turning a time series into supervised learning windows
- **LSTM forecasting** — building and training a stacked LSTM
- **Multi-step prediction** — recursively forecasting N days ahead
- **Visualization** — comparing predictions against actual values
- **Avoiding data leakage** — the #1 mistake in time series ML
