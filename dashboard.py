import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go
import numpy as np
import yfinance as yf
import difflib
import datetime as dt
import pytz

# ===============================
# CONFIGURATION
# ===============================
API_BASE = "http://127.0.0.1:5000"
st.set_page_config(page_title="Stock Forecast Dashboard", layout="wide")


# ===============================
# MARKET STATUS FUNCTION
# ===============================
def get_market_status():
    now = dt.datetime.now(pytz.timezone("Asia/Kolkata"))
    if now.weekday() >= 5:
        return "🔴 Market Closed Today (Weekend)"
    open_time = now.replace(hour=9, minute=15, second=0, microsecond=0)
    close_time = now.replace(hour=15, minute=30, second=0, microsecond=0)
    if now < open_time:
        return f"Market Opens at 9:15 AM (Now: {now.strftime('%I:%M %p')})"
    elif now > close_time:
        return "🔴 Market Closed for Today (Reopens Tomorrow)"
    else:
        return "Market Open"

status = get_market_status()
st.info(status)

# ===============================
# STOCK LIST
# ===============================
NSE_STOCKS = {
    "Tata Consultancy Services (TCS)": "TCS.NS",
    "Infosys (INFY)": "INFY.NS",
    "Reliance Industries (RELIANCE)": "RELIANCE.NS",
    "HDFC Bank (HDFCBANK)": "HDFCBANK.NS",
    "ICICI Bank (ICICIBANK)": "ICICIBANK.NS",
    "State Bank of India (SBIN)": "SBIN.NS",
    "Bharti Airtel (AIRTEL)": "BHARTIARTL.NS",
    "ITC Ltd (ITC)": "ITC.NS",
    "Hindustan Unilever (HUL)": "HINDUNILVR.NS",
    "Larsen & Toubro (LT)": "LT.NS",
    "Axis Bank (AXISBANK)": "AXISBANK.NS",
    "Maruti Suzuki (MARUTI)": "MARUTI.NS",
    "Bajaj Finance (BAJFINANCE)": "BAJFINANCE.NS",
    "UltraTech Cement (ULTRACEMCO)": "ULTRACEMCO.NS",
    "Adani Enterprises (ADANIENT)": "ADANIENT.NS"
}

# ===============================
# CACHE WRAPPERS
# ===============================
@st.cache_data(ttl=86400)
def get_historical_cached(symbol, period):
    resp = requests.get(f"{API_BASE}/historical", params={"symbol": symbol, "period": period})
    return resp.json() if resp.status_code == 200 else {}

@st.cache_data(ttl=86400)
def get_forecast_cached(symbol, days):
    resp = requests.get(f"{API_BASE}/predict", params={"symbol": symbol, "days": days})
    return resp.json() if resp.status_code == 200 else {}

@st.cache_data(ttl=86400)
def get_company_info(symbol):
    return yf.Ticker(symbol).info

# ===============================
# HEADER
# ===============================
st.markdown("""
<div class="card" style="text-align:center;">
    <h1><i data-lucide="line-chart"></i> Stock Forecast & Analytics Dashboard</h1>
    <p style="color:gray; font-size:16px;">Explore trends, visualize moving averages, and forecast stock prices using an LSTM-based model.</p>
</div>
""", unsafe_allow_html=True)

# ===============================
# SEARCH + SELECTION
# ===============================
st.markdown("<div class='section-title'><i data-lucide='search'></i> Stock Selection</div>", unsafe_allow_html=True)
col1, col2, col3 = st.columns([2, 1, 1])

with col1:
    search_term = st.text_input("Search or Type Stock Symbol", "", placeholder="e.g., TCS, BHARTIARTL.NS")
    all_choices = list(NSE_STOCKS.keys()) + list(NSE_STOCKS.values())
    matches = difflib.get_close_matches(search_term.upper(), all_choices, n=5, cutoff=0.3) if search_term else list(NSE_STOCKS.keys())
    stock_choice = st.selectbox("Select Stock", matches)
    if stock_choice in NSE_STOCKS:
        symbol = NSE_STOCKS[stock_choice]
        stock_name = stock_choice
    else:
        rev_map = {v: k for k, v in NSE_STOCKS.items()}
        stock_name = rev_map.get(stock_choice, stock_choice)
        symbol = stock_choice

with col2:
    period = st.selectbox("Historical Period", ["3mo", "6mo", "1y", "2y"], index=2)
with col3:
    days = st.slider("Forecast Days", 1, 30, 7)

st.markdown("---")

# ===============================
# SIDEBAR
# ===============================
st.sidebar.header(" Company Overview")
try:
    info = get_company_info(symbol)
    logo_url = info.get("logo_url")
    if logo_url:
        st.sidebar.image(logo_url, width=120)
    st.sidebar.subheader(stock_name)
    current_price = info.get("currentPrice")
    prev_close = info.get("previousClose")
    if current_price and prev_close:
        pct_change = ((current_price - prev_close) / prev_close) * 100
        color = "green" if pct_change >= 0 else "red"
        st.sidebar.markdown(f"<h3 style='color:{color};'>₹{current_price:.2f} ({pct_change:+.2f}%)</h3>", unsafe_allow_html=True)

    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**Sector:** {info.get('sector', 'N/A')}")
    st.sidebar.markdown(f"**Industry:** {info.get('industry', 'N/A')}")
    st.sidebar.markdown(f"**Market Cap:** ₹{info.get('marketCap', 0)/1e9:.2f} B")
    st.sidebar.markdown(f"**P/E Ratio:** {info.get('trailingPE', 'N/A')}")
    st.sidebar.markdown(f"**52W High:** ₹{info.get('fiftyTwoWeekHigh', 'N/A')}")
    st.sidebar.markdown(f"**52W Low:** ₹{info.get('fiftyTwoWeekLow', 'N/A')}")
    st.sidebar.markdown(f"**Avg Volume:** {info.get('averageVolume', 'N/A'):,}")
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Description")
    summary = info.get("longBusinessSummary", "Description not available.")
    st.sidebar.write(summary[:600] + ("..." if len(summary) > 600 else ""))

    pred_data = get_forecast_cached(symbol, days)
    st.sidebar.markdown(f" **Model last trained on:** {pred_data.get('trained_until', 'Unknown')}")

except Exception as e:
    st.sidebar.warning("Could not fetch company info.")

# ===============================
# FETCH & DISPLAY DATA
# ===============================
if st.button("🔍 Fetch Data & Predict", use_container_width=True):
    st.markdown("<div class='section-title'><i data-lucide='bar-chart-2'></i> Historical Data</div>", unsafe_allow_html=True)
    with st.spinner("Fetching historical data..."):
        hist_data = get_historical_cached(symbol, period)
    if not hist_data:
        st.stop()

    hist_df = pd.DataFrame(hist_data)
    hist_df["Date"] = pd.to_datetime(hist_df["Date"])
    hist_df = hist_df.sort_values("Date").reset_index(drop=True)
    for c in ["Close", "MA_20", "MA_50"]:
        if c in hist_df.columns:
            hist_df[c] = pd.to_numeric(hist_df[c], errors="coerce")
    hist_df.dropna(subset=["Close"], inplace=True)

    st.success(f"Fetched {len(hist_df)} records ({hist_df['Date'].min().date()} → {hist_df['Date'].max().date()})")

    latest_row = hist_df.iloc[-1]
    prev_row = hist_df.iloc[-2]
    current_price = latest_row["Close"]
    high_today = latest_row["High"]
    low_today = latest_row["Low"]
    prev_close = prev_row["Close"]
    pct_change = ((current_price - prev_close) / prev_close) * 100
    all_time_high = hist_df["High"].max()
    all_time_low = hist_df["Low"].min()

    # KPIs
    st.markdown("<div class='section-title'><i data-lucide='activity'></i> Key Market Insights</div>", unsafe_allow_html=True)
    col_a, col_b, col_c, col_d, col_e = st.columns(5)
    with col_a:
        st.markdown(f"<div class='kpi'><i data-lucide='activity' class='kpi-icon'></i><h4>Current Price</h4><h3>₹{current_price:.2f}</h3><p style='color:{'green' if pct_change>=0 else 'red'};'>{pct_change:+.2f}%</p></div>", unsafe_allow_html=True)
    with col_b:
        st.markdown(f"<div class='kpi'><i data-lucide='arrow-up' class='kpi-icon'></i><h4>Day High</h4><h3>₹{high_today:.2f}</h3></div>", unsafe_allow_html=True)
    with col_c:
        st.markdown(f"<div class='kpi'><i data-lucide='arrow-down' class='kpi-icon'></i><h4>Day Low</h4><h3>₹{low_today:.2f}</h3></div>", unsafe_allow_html=True)
    with col_d:
        st.markdown(f"<div class='kpi'><i data-lucide='trophy' class='kpi-icon'></i><h4>Period High</h4><h3>₹{all_time_high:.2f}</h3></div>", unsafe_allow_html=True)
    with col_e:
        st.markdown(f"<div class='kpi'><i data-lucide='moon' class='kpi-icon'></i><h4>Period Low</h4><h3>₹{all_time_low:.2f}</h3></div>", unsafe_allow_html=True)

    st.markdown("---")

    # Historical Chart
    hist_fig = go.Figure()
    hist_fig.add_trace(go.Scatter(x=hist_df["Date"], y=hist_df["Close"], name="Close", line=dict(color="#2563eb", width=2)))
    if "MA_20" in hist_df.columns:
        hist_fig.add_trace(go.Scatter(x=hist_df["Date"], y=hist_df["MA_20"], name="MA_20", line=dict(color="#f59e0b", dash="dash")))
    if "MA_50" in hist_df.columns:
        hist_fig.add_trace(go.Scatter(x=hist_df["Date"], y=hist_df["MA_50"], name="MA_50", line=dict(color="#16a34a", dash="dot")))

    hist_fig.update_layout(title=f"📉 {stock_name} — Historical Prices & MAs", xaxis_title="Date", yaxis_title="Price (INR)", height=550, template="plotly_white", hovermode="x unified")
    st.plotly_chart(hist_fig, use_container_width=True)

    # Forecast
    st.markdown("<div class='section-title'><i data-lucide='sparkles'></i> Forecast (LSTM Model)</div>", unsafe_allow_html=True)
    with st.spinner("Predicting future prices..."):
        pred_data = get_forecast_cached(symbol, days)
    preds = [float(p) for p in pred_data.get("forecast", [])]
    if not preds:
        st.error("No forecast data returned.")
        st.stop()

    future_dates = pd.bdate_range(start=hist_df["Date"].iloc[-1] + pd.Timedelta(days=1), periods=len(preds))
    forecast_fig = go.Figure()
    forecast_fig.add_trace(go.Scatter(x=hist_df["Date"], y=hist_df["Close"], name="Historical", line=dict(color="#2563eb", width=2)))
    forecast_fig.add_trace(go.Scatter(x=future_dates, y=preds, name="Forecast", mode="lines+markers", line=dict(color="crimson", width=3)))

    forecast_fig.update_layout(title=f"🔮 {stock_name} — {days}-Day Price Forecast", xaxis_title="Date", yaxis_title="Price (INR)", height=550, template="plotly_white", hovermode="x unified")
    st.plotly_chart(forecast_fig, use_container_width=True)

    forecast_df = pd.DataFrame({"Date": future_dates.date, "Forecast": preds})
    st.markdown("<div class='section-title'><i data-lucide='calendar'></i> Forecast Table</div>", unsafe_allow_html=True)
    st.dataframe(forecast_df.set_index("Date"))
