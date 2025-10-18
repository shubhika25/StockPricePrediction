import yfinance as yf
import pandas as pd

def fetch_stock_data(symbol, period="1y"):
    """Fetch clean OHLC data from Yahoo Finance."""
    df = yf.download(symbol, period=period, progress=False, auto_adjust=True)
    df.columns = [col[0] if isinstance(col, tuple) else col for col in df.columns]
    df.dropna(inplace=True)
    df.reset_index(inplace=True)
    return df

def compute_moving_averages(df):
    """Add simple moving averages for visual analysis."""
    df["MA_20"] = df["Close"].rolling(window=20).mean()
    df["MA_50"] = df["Close"].rolling(window=50).mean()
    df.dropna(inplace=True)
    return df
