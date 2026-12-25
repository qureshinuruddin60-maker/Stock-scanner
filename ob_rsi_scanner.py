"""
NSE Daily Order Block + RSI Live Scanner
----------------------------------------
Run locally:
    pip install streamlit yfinance pandas numpy
    streamlit run ob_rsi_scanner.py
"""

from __future__ import annotations

import datetime as dt
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import yfinance as yf

# ---------------------------------------------------------------------------
# Default liquid NSE stock universe (replace or expand via CSV upload)
# ---------------------------------------------------------------------------
DEFAULT_NSE_SYMBOLS: List[str] = [
    "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "BHARTIARTL", "INFY", "SBIN",
    "LT", "ITC", "HINDUNILVR", "KOTAKBANK", "AXISBANK", "BAJFINANCE", "MARUTI",
    "SUNPHARMA", "TITAN", "HCLTECH", "NTPC", "ONGC", "ADANIENT", "ADANIPORTS",
    "POWERGRID", "COALINDIA", "TATASTEEL", "JSWSTEEL", "M&M", "BAJAJFINSV",
    "ASIANPAINT", "ULTRATECH", "NESTLEIND", "WIPRO", "TECHM", "DRREDDY",
    "CIPLA", "APOLLOHOSP", "DIVISLAB", "EICHERMOT", "HEROMOTOCO", "BAJAJ-AUTO",
    "GRASIM", "HINDALCO", "INDUSINDBK", "BRITANNIA", "TATACONSUM", "SBILIFE",
    "HDFCLIFE", "BPCL", "IOC", "TRENT", "BEL", "HAL", "VEDL", "ZOMATO",
    "DLF", "CHOLAFIN", "TVSMOTOR", "PIDILITIND", "HAVELLS", "SIEMENS", "ABB",
    "GODREJCP", "DABUR", "MARICO", "COLPAL", "ICICIGI", "ICICIPRULI", "PNB",
    "BANKBARODA", "CANBK", "UNIONBANK", "INDHOTEL", "LUPIN", "AUROPHARMA",
    "TORNTPHARM", "BIOCON", "GAIL", "PFC", "RECLTD", "IRCTC", "IRFC", "RVNL",
    "BHEL", "SAIL", "NMDC", "HINDPETRO", "TATAPOWER", "JINDALSTEL", "ADANIPOWER",
    "ADANIGREEN", "POLYCAB", "DIXON", "PERSISTENT", "COFORGE", "LTIM", "MPHASIS",
    "TATACHEM", "VOLTAS", "MUTHOOTFIN", "BAJAJHLDNG", "AMBUJACEM", "ACC",
]


# ---------------------------------------------------------------------------
# Technical Indicators & Order Block Logic
# ---------------------------------------------------------------------------
def calculate_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """TradingView-compatible Wilder's RSI."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(100.0).where(avg_loss != 0, 100.0)


def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range (Wilder's smoothing)."""
    high_low = df["High"] - df["Low"]
    high_prev_close = (df["High"] - df["Close"].shift(1)).abs()
    low_prev_close = (df["Low"] - df["Close"].shift(1)).abs()
    tr = pd.concat([high_low, high_prev_close, low_prev_close], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


def find_unmitigated_order_blocks(
    df: pd.DataFrame,
    lookback_days: int = 90,
    impulse_atr_mult: float = 1.5,
    include_bearish: bool = False,
) -> List[Dict]:
    if len(df) < 25:
        return []

    work = df.tail(max(lookback_days + 20, 60)).copy().reset_index()
    work["ATR"] = calculate_atr(work, period=14)
    date_col = work.columns[0]

    order_blocks: List[Dict] = []
    n = len(work)
    start_idx = max(14, n - lookback_days)

    for i in range(start_idx, n - 3):
        c_open = float(work.loc[i, "Open"])
        c_high = float(work.loc[i, "High"])
        c_low = float(work.loc[i, "Low"])
        c_close = float(work.loc[i, "Close"])
        atr = float(work.loc[i, "ATR"])
        if np.isnan(atr) or atr <= 0:
            continue

        future_3 = work.iloc[i + 1 : i + 4]
        after_all = work.iloc[i + 3 :]
        ob_date = pd.to_datetime(work.loc[i, date_col]).strftime("%Y-%m-%d")

        is_bearish_candle = c_close < c_open
        if is_bearish_candle:
            max_high_3 = float(future_3["High"].max())
            impulse_move = max_high_3 - c_low
            broke_high = float(future_3["Close"].max()) > c_high

            if impulse_move >= impulse_atr_mult * atr and broke_high:
                if len(after_all) > 0 and float(after_all["Close"].min()) >= c_low * 0.995:
                    order_blocks.append(
                        {
                            "type": "Bullish OB",
                            "ob_low": round(c_low, 2),
                            "ob_high": round(c_high, 2),
                            "ob_date": ob_date,
                        }
                    )

        if include_bearish:
            is_bullish_candle = c_close > c_open
            if is_bullish_candle:
                min_low_3 = float(future_3["Low"].min())
                impulse_drop = c_high - min_low_3
                broke_low = float(future_3["Close"].min()) < c_low

                if impulse_drop >= impulse_atr_mult * atr and broke_low:
                    if len(after_all) > 0 and float(after_all["Close"].max()) <= c_high * 1.005:
                        order_blocks.append(
                            {
                                "type": "Bearish OB",
                                "ob_low": round(c_low, 2),
                                "ob_high": round(c_high, 2),
                                "ob_date": ob_date,
                            }
                        )

    return order_blocks


def check_ob_proximity(
    price: float, ob: Dict, proximity_pct: float
) -> Optional[Tuple[str, float]]:
    ob_low = ob["ob_low"]
    ob_high = ob["ob_high"]

    if ob_low <= price <= ob_high:
        return ("TOUCHING OB", 0.0)

    if ob["type"] == "Bullish OB" and price > ob_high:
        dist_pct = ((price - ob_high) / ob_high) * 100.0
        if dist_pct <= proximity_pct:
            return ("APPROACHING OB", round(dist_pct, 2))

    if ob["type"] == "Bearish OB" and price < ob_low:
        dist_pct = ((ob_low - price) / ob_low) * 100.0
        if dist_pct <= proximity_pct:
            return ("APPROACHING OB", round(dist_pct, 2))

    return None


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def get_market_cap_cr(symbol: str) -> Optional[float]:
    ticker = yf.Ticker(f"{symbol}.NS")
    try:
        mcap = ticker.fast_info.get("marketCap")
        if mcap:
            return float(mcap) / 1e7
    except Exception:
        pass
    try:
        info = ticker.info
        mcap = info.get("marketCap")
        if mcap:
            return float(mcap) / 1e7
    except Exception:
        pass
    return None


def fetch_market_caps_parallel(symbols: List[str], max_workers: int = 10) -> Dict[str, Optional[float]]:
    caps: Dict[str, Optional[float]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {executor.submit(get_market_cap_cr, sym): sym for sym in symbols}
        for fut in as_completed(future_map):
            sym = future_map[fut]
            try:
                caps[sym] = fut.result()
            except Exception:
                caps[sym] = None
    return caps


def extract_symbol_df(batch_df: pd.DataFrame, ticker: str, single: bool) -> Optional[pd.DataFrame]:
    if batch_df is None or batch_df.empty:
        return None
    try:
        if single:
            sub = batch_df.copy()
        else:
            if ticker not in batch_df.columns.get_level_values(0):
                return None
            sub = batch_df[ticker].copy()
        sub = sub.dropna(subset=["Open", "High", "Low", "Close"])
        return sub if not sub.empty else None
    except Exception:
        return None


def run_scan(
    symbols: List[str],
    min_mcap_cr: float,
    rsi_min: float,
    rsi_max: float,
    proximity_pct: float,
    lookback_days: int,
    impulse_atr_mult: float,
    include_bearish: bool,
) -> pd.DataFrame:
    mcap_map = fetch_market_caps_parallel(symbols)
    eligible_symbols = [
        s for s in symbols if (mcap_map.get(s) is not None and mcap_map[s] >= min_mcap_cr)
    ]
    if not eligible_symbols:
        return pd.DataFrame()

    eligible_tickers = [f"{s}.NS" for s in eligible_symbols]
    batch_df = yf.download(
        tickers=eligible_tickers,
        period="6mo",
        interval="1d",
        group_by="ticker",
        auto_adjust=True,
        progress=False,
        threads=True,
    )

    rows: List[Dict] = []
    for sym in eligible_symbols:
        ticker = f"{sym}.NS"
        df = extract_symbol_df(batch_df, ticker, single=(len(eligible_tickers) == 1))
        if df is None or len(df) < 30:
            continue

        rsi_series = calculate_rsi(df["Close"], period=14)
        current_rsi = float(rsi_series.iloc[-1])
        if not (rsi_min <= current_rsi <= rsi_max):
            continue

        ltp = float(df["Close"].iloc[-1])
        obs = find_unmitigated_order_blocks(
            df,
            lookback_days=lookback_days,
            impulse_atr_mult=impulse_atr_mult,
            include_bearish=include_bearish,
        )

        best_match = None
        for ob in reversed(obs):
            prox = check_ob_proximity(ltp, ob, proximity_pct)
            if prox is not None:
                status, dist_pct = prox
                if best_match is None or dist_pct < best_match["dist_pct"]:
                    best_match = {
                        "status": status,
                        "dist_pct": dist_pct,
                        **ob,
                    }

        if best_match is not None:
            rows.append(
                {
                    "Symbol": sym,
                    "Status": best_match["status"],
                    "OB Type": best_match["type"],
                    "LTP (₹)": round(ltp, 2),
                    "OB Low (₹)": best_match["ob_low"],
                    "OB High (₹)": best_match["ob_high"],
                    "Distance (%)": best_match["dist_pct"],
                    "RSI (14)": round(current_rsi, 2),
                    "Market Cap (₹ Cr)": round(mcap_map[sym], 0),
                    "OB Date": best_match["ob_date"],
                    "TradingView": f"https://www.tradingview.com/chart/?symbol=NSE:{sym}",
                }
            )

    if not rows:
        return pd.DataFrame()

    result = pd.DataFrame(rows)
    result = result.sort_values(
        by=["Distance (%)", "Market Cap (₹ Cr)"], ascending=[True, False]
    ).reset_index(drop=True)
    return result


def play_alert_beep() -> None:
    components.html(
        """
        <script>
        try {
            const ctx = new (window.AudioContext || window.webkitAudioContext)();
            const osc = ctx.createOscillator();
            const gain = ctx.createGain();
            osc.type = 'sine';
            osc.frequency.setValueAtTime(880, ctx.currentTime);
            gain.gain.setValueAtTime(0.15, ctx.currentTime);
            gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.5);
            osc.connect(gain);
            gain.connect(ctx.destination);
            osc.start();
            osc.stop(ctx.currentTime + 0.5);
        } catch (e) {}
        </script>
        """,
        height=0,
    )


def parse_uploaded_symbols(uploaded_file) -> List[str]:
    try:
        df = pd.read_csv(uploaded_file)
        for col in df.columns:
            if col.strip().lower() in ("symbol", "nsecode", "ticker", "stock"):
                syms = (
                    df[col]
                    .dropna()
                    .astype(str)
                    .str.strip()
                    .str.upper()
                    .str.replace(".NS", "", regex=False)
                )
                return sorted(set(s for s in syms if s))
    except Exception:
        pass
    return []


st.set_page_config(
    page_title="Daily OB + RSI Stock Scanner",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Daily Order Block + RSI Stock Scanner (NSE)")
st.caption(
    "Filters stocks by Market Cap, Daily RSI (14), and proximity to Daily Order Blocks "
    "so you get an early heads-up before price touches the zone."
)

if "seen_alerts" not in st.session_state:
    st.session_state.seen_alerts = set()

with st.sidebar:
    st.header("Scanner Filters")
    min_mcap_cr = st.number_input("Min Market Cap (₹ Cr)", value=1000, min_value=100, step=100)
    rsi_min, rsi_max = st.slider("Daily RSI (14) Range", 10.0, 90.0, (30.0, 50.0), step=1.0)
    proximity_pct = st.slider(
        "Early Alert Buffer (% from OB)",
        min_value=0.1,
        max_value=5.0,
        value=1.5,
        step=0.1,
        help="Alerts when price is within this % distance before touching the Order Block.",
    )
    lookback_days = st.slider("OB Lookback (Trading Days)", 20, 120, 90, step=5)
    impulse_atr_mult = st.slider("OB Impulse Strength (× ATR)", 1.0, 3.0, 1.5, step=0.1)
    include_bearish = st.checkbox("Include Bearish Order Blocks", value=False)

    st.divider()
    st.header("Auto-Refresh & Alert")
    auto_refresh = st.checkbox("Enable Auto-Refresh", value=False)
    refresh_mins = st.selectbox("Refresh Interval (minutes)", [1, 2, 5, 15], index=1)
    sound_alert = st.checkbox("Play Sound on New Match", value=True)

    st.divider()
    st.header("Stock List")
    uploaded = st.file_uploader(
        "Upload CSV (NSE Nifty 500 / Chartink export)", type=["csv"]
    )
    custom_text = st.text_area(
        "Or paste extra symbols (comma-separated)",
        placeholder="e.g. TATAMOTORS, SUZLON, IREDA",
    )

symbols = list(DEFAULT_NSE_SYMBOLS)
if uploaded is not None:
    uploaded_syms = parse_uploaded_symbols(uploaded)
    if uploaded_syms:
        symbols = uploaded_syms
        st.sidebar.success(f"Loaded {len(uploaded_syms)} symbols from CSV.")
    else:
        st.sidebar.error("CSV must contain a 'Symbol' or 'NSECode' column.")

if custom_text.strip():
    extra = [
        s.strip().upper().replace(".NS", "")
        for s in custom_text.split(",")
        if s.strip()
    ]
    symbols = sorted(set(symbols + extra))

col_btn, col_info = st.columns([1, 4])
with col_btn:
    manual_refresh = st.button("🔄 Refresh Now", type="primary", use_container_width=True)
with col_info:
    st.write(
        f"**Scanning:** `{len(symbols)}` NSE stocks | "
        f"**MCap ≥** ₹{min_mcap_cr:,} Cr | "
        f"**RSI:** {rsi_min:.0f}–{rsi_max:.0f} | "
        f"**Alert Buffer:** ≤ {proximity_pct:.1f}%"
    )

with st.spinner("Scanning Daily charts, RSI (14), Market Cap, and Order Blocks..."):
    result_df = run_scan(
        symbols=symbols,
        min_mcap_cr=float(min_mcap_cr),
        rsi_min=float(rsi_min),
        rsi_max=float(rsi_max),
        proximity_pct=float(proximity_pct),
        lookback_days=int(lookback_days),
        impulse_atr_mult=float(impulse_atr_mult),
        include_bearish=bool(include_bearish),
    )

now_str = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
st.caption(f"Last updated: **{now_str}**")

if result_df.empty:
    st.info(
        "Abhi koi stock is criteria (Market Cap + Daily RSI + OB Proximity) se match nahi hua. "
        "Proximity Buffer (%) badha kar ya Auto-Refresh on karke dobara check karein."
    )
else:
    touching_count = int((result_df["Status"] == "TOUCHING OB").sum())
    approaching_count = int((result_df["Status"] == "APPROACHING OB").sum())

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Matches", len(result_df))
    m2.metric("Touching OB Now", touching_count)
    m3.metric("Approaching OB (Early Alert)", approaching_count)

    current_keys = {
        f"{r['Symbol']}_{r['Status']}_{r['OB Date']}"
        for _, r in result_df.iterrows()
    }
    new_keys = current_keys - st.session_state.seen_alerts
    if new_keys:
        new_syms = sorted({k.split("_")[0] for k in new_keys})
        st.warning(f"🔔 New Alert: **{', '.join(new_syms)}**")
        if sound_alert:
            play_alert_beep()
    st.session_state.seen_alerts = current_keys

    st.dataframe(
        result_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "TradingView": st.column_config.LinkColumn(
                "TradingView Chart", display_text="Open Chart ↗"
            ),
            "Market Cap (₹ Cr)": st.column_config.NumberColumn(format="₹%.0f Cr"),
            "LTP (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "OB Low (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "OB High (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "Distance (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "RSI (14)": st.column_config.NumberColumn(format="%.2f"),
        },
    )

st.caption(
    "⚠️ Note: Yahoo Finance data thoda delayed ho sakta hai aur 'exact 1–15 minute pehle' ki "
    "bhavishyavani संभव nahi hoti—isliye yeh tool OB zone se **Distance (%)** buffer ke "
    "hisab se pehle alert deta hai. Trade lene se pehle TradingView chart par khud confirm karein."
)

if auto_refresh and not manual_refresh:
    time.sleep(refresh_mins * 60)
    st.rerun()
