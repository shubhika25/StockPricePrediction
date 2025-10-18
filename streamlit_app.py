import streamlit as st
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import torch
import numpy as np
import os
from utils.model_utils import train_or_load_model, forecast_next_days

st.set_page_config(page_title="LSTM Stock Forecast", layout="wide")

st.title("📈 Stock Price Forecast (LSTM Model)")

# --- Sidebar ---
st.sidebar.header("Stock Settings")
symbol = st.sidebar.text_input("Enter Stock Symbol", "TCS.NS")
days = st.sidebar.slider("Forecast Days", 7, 30, 7)

# --- Fetch Historical Data ---
st.write(f"### Historical Data for {symbol}")
df = yf.download(symbol, period="1y")
df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]
df['MA_20'] = df['Close'].rolling(window=20).mean()
df['MA_50'] = df['Close'].rolling(window=50).mean()

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(df['Close'], label="Close Price", linewidth=2)
ax.plot(df['MA_20'], label="MA_20", linestyle='--')
ax.plot(df['MA_50'], label="MA_50", linestyle='--')
ax.legend()
st.pyplot(fig)

# --- Forecast ---
if st.button("🔮 Generate Forecast"):
    model, scaler = train_or_load_model(symbol, df)
    preds = forecast_next_days(model, scaler, df, days)
    st.success(f"Forecast generated for next {days} days!")

    future_dates = pd.date_range(df.index[-1], periods=days+1, freq="B")[1:]
    pred_df = pd.DataFrame({"Date": future_dates, "Forecast": preds})

    fig2, ax2 = plt.subplots(figsize=(12, 5))
    ax2.plot(df.index[-100:], df['Close'][-100:], label="Historical Close", color='gray')
    ax2.plot(pred_df["Date"], pred_df["Forecast"], label="Forecast", color='blue', linewidth=2)
    ax2.set_title(f"{symbol} - Next {days} Day Forecast")
    ax2.legend()
    st.pyplot(fig2)
