import tkinter as tk
from tkinter import messagebox
import threading
import yfinance as yf
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import matplotlib.pyplot as plt

# ---------------- LSTM MODEL ----------------
def build_lstm_model(data, predict_days):
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(data[['Close']])

    x, y = [], []
    for i in range(60, len(scaled_data) - predict_days):
        x.append(scaled_data[i-60:i, 0])
        y.append(scaled_data[i:i + predict_days, 0])

    x, y = np.array(x), np.array(y)
    x = x.reshape((x.shape[0], x.shape[1], 1))

    model = Sequential()
    model.add(LSTM(50, return_sequences=True, input_shape=(x.shape[1], 1)))
    model.add(LSTM(50))
    model.add(Dense(predict_days))

    model.compile(optimizer='adam', loss='mean_squared_error')

    print("Training model...")
    model.fit(x, y, epochs=2, batch_size=32, verbose=1)  # keep 2 for speed
    print("Training complete!")

    return model, scaler

# ---------------- PREDICTION FUNCTION ----------------
def predict_stock():
    symbol = entry_symbol.get().upper()

    try:
        days = int(entry_days.get())
        if days > 30:
            messagebox.showwarning("Too long", "Please enter 30 or fewer days.")
            return
    except ValueError:
        messagebox.showerror("Error", "Enter a valid number for days.")
        return

    try:
        print("Downloading stock data...")
        data = yf.download(symbol, period="1y")

        if data.empty:
            messagebox.showerror("Error", "Invalid stock symbol or no data.")
            return

        model, scaler = build_lstm_model(data, days)

        last_60 = data['Close'][-60:].values.reshape(-1, 1)
        scaled_input = scaler.transform(last_60)
        input_seq = scaled_input.reshape(1, 60, 1)

        print("Predicting future prices...")
        predicted_scaled = model.predict(input_seq)[0]
        predicted = scaler.inverse_transform(predicted_scaled.reshape(-1, 1)).flatten()

        # ---------------- PLOT ----------------
        plt.figure(figsize=(10, 5))
        plt.plot(data.index, data['Close'], label="Actual Price")
        future_dates = pd.date_range(start=data.index[-1] + pd.Timedelta(days=1), periods=days)
        plt.plot(future_dates, predicted, 'r--', label='Predicted Price')

        plt.title(f"{symbol} Price Prediction for next {days} days")
        plt.xlabel("Date")
        plt.ylabel("Price")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.pause(0.1)
        plt.show()

    except Exception as e:
        messagebox.showerror("Error", str(e))

# ---------------- GUI ----------------
root = tk.Tk()
root.title("LSTM Stock Price Predictor")

tk.Label(root, text="Stock Symbol (e.g., AAPL, TSLA):").grid(row=0, column=0, padx=10, pady=10)
entry_symbol = tk.Entry(root)
entry_symbol.grid(row=0, column=1, padx=10, pady=10)

tk.Label(root, text="Days to Predict (max 30):").grid(row=1, column=0, padx=10, pady=10)
entry_days = tk.Entry(root)
entry_days.insert(0, "7")
entry_days.grid(row=1, column=1, padx=10, pady=10)

tk.Button(
    root,
    text="Predict",
    command=lambda: threading.Thread(target=predict_stock).start()
).grid(row=2, column=0, columnspan=2, pady=20)

root.mainloop()
