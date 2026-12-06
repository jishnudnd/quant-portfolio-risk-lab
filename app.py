import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

from risk_engine import compute_daily_returns, grid_search_max_sharpe, portfolio_metrics

st.set_page_config(page_title="Portfolio & Risk Lab", layout="wide")
st.title("Multi-Asset Portfolio & Risk Metrics Calculator")
st.caption("Explore diversification, Sharpe ratio, Historical VaR, and Expected Shortfall (CVaR).")

col_in1, col_in2, col_in3 = st.columns(3)
t1 = col_in1.text_input("Asset 1 Ticker", value="SPY").upper().strip()
t2 = col_in2.text_input("Asset 2 Ticker", value="TLT").upper().strip()
t3 = col_in3.text_input("Asset 3 Ticker", value="GLD").upper().strip()

tickers = [t for t in [t1, t2, t3] if t]
if len(tickers) < 2:
    st.warning("Enter at least 2 tickers to compare portfolio risk.")
    st.stop()

period = st.selectbox("Lookback Window", ["1y", "2y", "5y"], index=1)
rf_rate = st.slider("Annual Risk-Free Rate (%)", min_value=0.0, max_value=8.0, value=2.0, step=0.25) / 100.0

raw = yf.download(tickers, period=period, auto_adjust=True, progress=False)
if isinstance(raw.columns, pd.MultiIndex):
    prices = raw["Close"][tickers].dropna()
else:
    prices = raw[tickers].dropna()

if prices.empty:
    st.error("No price data returned. Check your ticker symbols.")
    st.stop()

returns = compute_daily_returns(prices)

st.subheader("Portfolio Weights")
w_cols = st.columns(len(tickers))
raw_weights = []
for i, ticker in enumerate(tickers):
    default_w = round(1.0 / len(tickers), 2)
    w_val = w_cols[i].slider(f"{ticker} weight", 0.0, 1.0, default_w, 0.05, key=f"w_{ticker}")
    raw_weights.append(w_val)

def apply_optimized_weights(returns_df, risk_free_rate, ticker_list):
    opt_w, _ = grid_search_max_sharpe(returns_df, risk_free_rate=risk_free_rate)
    for i, ticker in enumerate(ticker_list):
        st.session_state[f"w_{ticker}"] = float(round(opt_w[i], 2))


st.button(
    "Optimize Weights (Grid Search Max Sharpe)",
    on_click=apply_optimized_weights,
    args=(returns, rf_rate, tickers),
)

weights_arr = np.array(raw_weights, dtype=float)
if np.sum(weights_arr) == 0:
    weights_arr = np.ones(len(tickers)) / len(tickers)
else:
    weights_arr = weights_arr / np.sum(weights_arr)

metrics = portfolio_metrics(weights_arr, returns, risk_free_rate=rf_rate)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Annualized Return", f"{metrics['ann_return'] * 100:.2f}%")
m2.metric("Annualized Volatility", f"{metrics['ann_vol'] * 100:.2f}%")
m3.metric("Sharpe Ratio", f"{metrics['sharpe']:.2f}")
m4.metric("95% Daily VaR / CVaR", f"{metrics['var_95'] * 100:.2f}% / {metrics['cvar_95'] * 100:.2f}%")

st.subheader("Daily Return Distribution")
hist_counts, bin_edges = np.histogram(metrics["daily_series"] * 100, bins=40)
hist_df = pd.DataFrame(
    {"Frequency": hist_counts},
    index=[f"{bin_edges[i]:.1f}%" for i in range(len(hist_counts))],
)
st.bar_chart(hist_df)

st.subheader("Normalized Price Growth")
norm_prices = prices / prices.iloc[0] * 100.0
st.line_chart(norm_prices)
