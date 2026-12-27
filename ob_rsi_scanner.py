"""
NSE Daily Order Block + RSI Live Scanner (All Nifty 500 / Total Market 750)
---------------------------------------------------------------------------
Run locally:
    pip install streamlit yfinance pandas numpy
    streamlit run ob_rsi_scanner.py
"""

from __future__ import annotations

import datetime as dt
import io
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import yfinance as yf

NSE_URLS = {
    "Nifty 500 (~500 stocks - Recommended)": "https://archives.nseindia.com/content/indices/ind_nifty500list.csv",
    "Nifty Total Market (~750 stocks)": "https://archives.nseindia.com/content/indices/ind_niftytotalmarket_list.csv",
}

FALLBACK_NSE_SYMBOLS: List[str] = [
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


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def load_nse_universe(url: str) -> Tuple[List[str], str]:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept": "text/csv,application/xhtml+xml,*/*",
        "Referer": "https://www.nseindia.com/",
    }
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=15) as resp:
            text = resp.read().decode("utf-8", errors="ignore")
        df = pd.read_csv(io.StringIO(text))
        for col in df.columns:
            if col.strip().lower() in ("symbol", "nsecode", "ticker"):
                syms = df[col].dropna().astype(str).str.strip().str.upper()
                clean = sorted(set(s for s in syms if s and s != "SYMBOL"))
                if len(clean) >= 100:
                    return clean, "live"
    except Exception:
        pass
    return FALLBACK_NSE_SYMBOLS, "fallback"


def calculate_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(100.0).where(avg_loss != 0, 100.0)


def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high_low = df["High"] - df["Low"]
    high_prev_close = (df["High"] - df["Close"].shift(1)).abs()
    low_prev_close = (df["Low"] - df["Close"].shift(1)).abs()
    tr = pd.concat([high_low, high_prev_close, low_prev_close], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


def find_unmitigated_order_blocks(
    df: pd.DataFrame,
    lookback_days: int = 120,
    impulse_atr_mult: float = 1.4,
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

        if c_close < c_open:
            max_high_3 = float(future_3["High"].max())
            impulse_move = max_high_3 - c_low
            broke_high = float(future_3["Close"].max()) > c_high

            if impulse_move >= impulse_atr_mult * atr and broke_high:
                if len(after_all) > 0 and float(after_all["Close"].min()) >= c_low * 0.99:
                    order_blocks.append(
                        {
                            "type": "Bullish OB",
                            "ob_low": round(c_low, 2),
                            "ob_high": round(c_high, 2),
                            "ob_date": ob_date,
                        }
                    )

        if include_bearish and c_close > c_open:
            min_low_3 = float(future_3["Low"].min())
            impulse_drop = c_high - min_low_3
            broke_low = float(future_3["Close"].min()) < c_low

            if impulse_drop >= impulse_atr_mult * atr and broke_low:
                if len(after_all) > 0 and float(after_all["Close"].max()) <= c_high * 1.01:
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


def fetch_market_caps_parallel(symbols: List[str], max_workers: int = 8) -> Dict[str, Optional[float]]:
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
    chunk_size = 100
    chunks = [symbols[i : i + chunk_size] for i in range(0, len(symbols), chunk_size)]
    progress_bar = st.progress(0, text="Scanning Daily charts & Order Blocks...")

    candidates: List[Dict] = []

    for idx, chunk in enumerate(chunks):
        tickers = [f"{s}.NS" for s in chunk]
        try:
            batch_df = yf.download(
                tickers=tickers,
                period="6mo",
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                progress=False,
                threads=True,
            )
        except Exception:
            batch_df = None

        single = len(tickers) == 1
        for sym in chunk:
            df = extract_symbol_df(batch_df, f"{sym}.NS", single=single)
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
                        best_match = {"status": status, "dist_pct": dist_pct, **ob}

            if best_match is not None:
                candidates.append(
                    {
                        "Symbol": sym,
                        "Status": best_match["status"],
                        "OB Type": best_match["type"],
                        "LTP (₹)": round(ltp, 2),
                        "OB Low (₹)": best_match["ob_low"],
                        "OB High (₹)": best_match["ob_high"],
                        "Distance (%)": best_match["dist_pct"],
                        "RSI (14)": round(current_rsi, 2),
                        "OB Date": best_match["ob_date"],
                        "TradingView": f"https://www.tradingview.com/chart/?symbol=NSE:{sym}",
                    }
                )

        progress_bar.progress(
            (idx + 1) / max(len(chunks), 1),
            text=f"Scanned {min((idx + 1) * chunk_size, len(symbols))}/{len(symbols)} stocks...",
        )

    if not candidates:
        progress_bar.empty()
        return pd.DataFrame()

    progress_bar.progress(1.0, text=f"Checking Market Cap for {len(candidates)} matched stocks...")
    matched_syms = [c["Symbol"] for c in candidates]
    mcap_map = fetch_market_caps_parallel(matched_syms)
    progress_bar.empty()

    final_rows: List[Dict] = []
    for c in candidates:
        mcap = mcap_map.get(c["Symbol"])
        if mcap is not None and mcap < min_mcap_cr:
            continue
        c["Market Cap (₹ Cr)"] = round(mcap, 0) if mcap is not None else np.nan
        final_rows.append(c)

    if not final_rows:
        return pd.DataFrame()

    result = pd.DataFrame(final_rows)
    cols = [
        "Symbol", "Status", "OB Type", "LTP (₹)", "OB Low (₹)", "OB High (₹)",
        "Distance (%)", "RSI (14)", "Market Cap (₹ Cr)", "OB Date", "TradingView",
    ]
    result = result[cols].sort_values(
        by=["Distance (%)", "Market Cap (₹ Cr)"], ascending=[True, False], na_position="last"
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
    page_title="Daily OB + RSI Stock Scanner (All NSE)",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Daily Order Block + RSI Stock Scanner (NSE)")
st.caption(
    "Scans Nifty 500 / Nifty Total Market (750 stocks) — ONLY Daily Bullish Order Blocks (Demand Zones), MCap ≥ ₹1,000 Cr, "
    "Daily RSI (14), and stocks touching or approaching Daily Order Blocks."
)

if "seen_alerts" not in st.session_state:
    st.session_state.seen_alerts = set()

with st.sidebar:
    st.header("Stock Universe")
    universe_choice = st.selectbox("Which stocks to scan?", list(NSE_URLS.keys()), index=0)
    uploaded = st.file_uploader("Or upload custom CSV (Chartink / NSE)", type=["csv"])
    custom_text = st.text_area("Extra symbols (comma-separated)", placeholder="e.g. TATAMOTORS, SUZLON, IREDA")

    st.divider()
    st.header("Scanner Filters")
    min_mcap_cr = st.number_input("Min Market Cap (₹ Cr)", value=1000, min_value=100, step=100)
    rsi_min, rsi_max = st.slider("Daily RSI (14) Range", 10.0, 90.0, (20.0, 50.0), step=1.0)
    proximity_pct = st.slider(
        "Early Alert Buffer (% from OB)",
        min_value=0.1,
        max_value=5.0,
        value=1.5,
        step=0.1,
        help="Alerts when price is within this % distance before touching the Order Block.",
    )
    lookback_days = st.slider("OB Lookback (Trading Days)", 20, 120, 120, step=5)
    impulse_atr_mult = st.slider("OB Impulse Strength (× ATR)", 0.8, 3.0, 1.4, step=0.1)
    include_bearish = st.checkbox("Include Bearish Order Blocks (Optional)", value=False)

    st.divider()
    st.header("Auto-Refresh & Alert")
    auto_refresh = st.checkbox("Enable Auto-Refresh", value=True)
    refresh_mins = st.selectbox("Refresh Interval (minutes)", [1, 2, 5, 15], index=3)
    sound_alert = st.checkbox("Play Sound on New Match", value=True)

symbols, source_mode = load_nse_universe(NSE_URLS[universe_choice])
if uploaded is not None:
    uploaded_syms = parse_uploaded_symbols(uploaded)
    if uploaded_syms:
        symbols = uploaded_syms
        source_mode = "csv"
        st.sidebar.success(f"Loaded {len(uploaded_syms)} symbols from CSV.")
    else:
        st.sidebar.error("CSV must contain a 'Symbol' or 'NSECode' column.")

if custom_text.strip():
    extra = [s.strip().upper().replace(".NS", "") for s in custom_text.split(",") if s.strip()]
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

if source_mode == "fallback":
    st.warning(
        "NSE live list download temporarily blocked on cloud server—scanning built-in "
        f"{len(symbols)} liquid stocks. You can upload Nifty 500 CSV from the sidebar anytime."
    )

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
        "Abhi koi stock is criteria se match nahi hua. Sidebar me Early Alert Buffer (%) "
        "ya RSI range thoda badha kar dobara check karein."
    )
else:
    touching_count = int((result_df["Status"] == "TOUCHING OB").sum())
    approaching_count = int((result_df["Status"] == "APPROACHING OB").sum())

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Matches", len(result_df))
    m2.metric("Touching OB Now", touching_count)
    m3.metric("Approaching OB (Early Alert)", approaching_count)

    current_keys = {f"{r['Symbol']}_{r['Status']}_{r['OB Date']}" for _, r in result_df.iterrows()}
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
            "TradingView": st.column_config.LinkColumn("TradingView Chart", display_text="Open Chart ↗"),
            "Market Cap (₹ Cr)": st.column_config.NumberColumn(format="₹%.0f Cr"),
            "LTP (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "OB Low (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "OB High (₹)": st.column_config.NumberColumn(format="₹%.2f"),
            "Distance (%)": st.column_config.NumberColumn(format="%.2f%%"),
            "RSI (14)": st.column_config.NumberColumn(format="%.2f"),
        },
    )

st.caption(
    "⚠️ Note: Yahoo Finance data thoda delayed ho sakta hai. Trade lene se pehle "
    "TradingView chart par khud confirm zaroor karein."
)

if auto_refresh and not manual_refresh:
    time.sleep(refresh_mins * 60)
    st.rerun()
