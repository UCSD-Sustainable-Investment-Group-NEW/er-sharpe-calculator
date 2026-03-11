import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import date, timedelta

st.set_page_config(page_title="Portfolio Rolling Sharpe Ratio", layout="wide")
st.title("Portfolio Rolling Sharpe Ratio")

# ── Session state init ────────────────────────────────────────────────────────
if "rows" not in st.session_state:
    st.session_state.rows = [{"ticker": "SPY", "weight": 1.0}]

def add_row():
    st.session_state.rows.append({"ticker": "", "weight": 0.0})

def remove_row(i):
    st.session_state.rows.pop(i)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Portfolio")

    for i, row in enumerate(st.session_state.rows):
        c1, c2, c3 = st.columns([3, 2, 1])
        st.session_state.rows[i]["ticker"] = c1.text_input(
            "Ticker", value=row["ticker"], key=f"t_{i}", label_visibility="collapsed",
            placeholder="TICKER"
        ).upper().strip()
        st.session_state.rows[i]["weight"] = c2.number_input(
            "Weight", value=float(row["weight"]), min_value=0.0,
            step=0.05, key=f"w_{i}", label_visibility="collapsed"
        )
        if len(st.session_state.rows) > 1:
            if c3.button("✕", key=f"rm_{i}"):
                remove_row(i)
                st.rerun()

    st.button("＋ Add ticker", on_click=add_row, use_container_width=True)

    total_w = sum(r["weight"] for r in st.session_state.rows)
    if abs(total_w - 1.0) > 0.005:
        st.warning(f"Weights sum to **{total_w:.3f}** — will be normalized to 1.")

    st.divider()
    st.header("Date Range")
    start_date = st.date_input("Start", value=date.today() - timedelta(days=5 * 365))
    end_date   = st.date_input("End",   value=date.today())

    st.divider()
    st.header("Sharpe Settings")
    window = st.slider("Rolling window (trading days)", min_value=5, max_value=504, value=63)
    rf_pct = st.number_input("Annual risk-free rate (%)", value=0.0, min_value=0.0,
                              max_value=20.0, step=0.1)

    run = st.button("Calculate", type="primary", use_container_width=True)

# ── Main panel ────────────────────────────────────────────────────────────────
if not run:
    st.info("Configure your portfolio in the sidebar, then click **Calculate**.")
    st.stop()

# Collect valid rows
valid_rows = [r for r in st.session_state.rows if r["ticker"]]
if not valid_rows:
    st.error("Add at least one ticker.")
    st.stop()

if start_date >= end_date:
    st.error("Start date must be before end date.")
    st.stop()

tickers = [r["ticker"] for r in valid_rows]
weights = np.array([r["weight"] for r in valid_rows], dtype=float)
weights /= weights.sum()          # normalize

# ── Fetch data ────────────────────────────────────────────────────────────────
with st.spinner("Fetching price data…"):
    if len(tickers) == 1:
        raw = yf.download(tickers[0], start=start_date, end=end_date,
                          auto_adjust=True, progress=False)
        prices = raw[["Close"]].rename(columns={"Close": tickers[0]})
    else:
        raw = yf.download(tickers, start=start_date, end=end_date,
                          auto_adjust=True, progress=False)
        prices = raw["Close"]

prices = prices.dropna(how="all")

# Warn about any tickers with no data
missing = [t for t in tickers if t not in prices.columns]
if missing:
    st.warning(f"No data returned for: {', '.join(missing)}. They will be excluded.")
    mask  = [t not in missing for t in tickers]
    tickers = [t for t, m in zip(tickers, mask) if m]
    weights = weights[[m for m in mask]]
    weights /= weights.sum()
    prices  = prices[tickers]

prices = prices.dropna()

if prices.empty:
    st.error("No price data available for the selected tickers and date range.")
    st.stop()

# ── Compute rolling Sharpe ────────────────────────────────────────────────────
returns      = prices.pct_change().dropna()
port_returns = (returns[tickers] * weights).sum(axis=1)

daily_rf       = (1 + rf_pct / 100) ** (1 / 252) - 1
excess         = port_returns - daily_rf
rolling_mean   = excess.rolling(window).mean()
rolling_std    = excess.rolling(window).std()
rolling_sharpe = (rolling_mean / rolling_std) * np.sqrt(252)

valid_sharpe = rolling_sharpe.dropna()

# ── Summary metrics ───────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
def fmt(v):
    return f"{v:.2f}" if pd.notna(v) else "—"

c1.metric("Current",  fmt(valid_sharpe.iloc[-1] if len(valid_sharpe) else np.nan))
c2.metric("Average",  fmt(valid_sharpe.mean()))
c3.metric("Max",      fmt(valid_sharpe.max()))
c4.metric("Min",      fmt(valid_sharpe.min()))

# ── Chart ─────────────────────────────────────────────────────────────────────
label = ", ".join(f"{t} {w:.0%}" for t, w in zip(tickers, weights))

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=rolling_sharpe.index,
    y=rolling_sharpe.values,
    mode="lines",
    name=f"{window}-day Sharpe",
    line=dict(width=2),
    hovertemplate="%{x|%Y-%m-%d}<br>Sharpe: %{y:.3f}<extra></extra>",
))

# Reference lines
fig.add_hline(y=0,  line_dash="dash", line_color="red",   opacity=0.6, annotation_text="0")
fig.add_hline(y=1,  line_dash="dot",  line_color="green", opacity=0.4, annotation_text="1")
fig.add_hline(y=-1, line_dash="dot",  line_color="red",   opacity=0.4, annotation_text="-1")

fig.update_layout(
    title=f"Rolling {window}-Day Annualized Sharpe Ratio  |  {label}",
    xaxis_title="Date",
    yaxis_title="Sharpe Ratio (annualized)",
    hovermode="x unified",
    height=520,
    margin=dict(l=50, r=30, t=60, b=50),
)

st.plotly_chart(fig, use_container_width=True)

# ── Portfolio weights table ───────────────────────────────────────────────────
with st.expander("Portfolio composition"):
    df_w = pd.DataFrame({"Ticker": tickers, "Weight": [f"{w:.2%}" for w in weights]})
    st.dataframe(df_w, hide_index=True, use_container_width=False)
