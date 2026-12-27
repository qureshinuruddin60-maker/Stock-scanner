"""
NSE Daily Bullish Order Block Scanner (Combined SMC + Impulse OB)
-----------------------------------------------------------------
Detects BOTH:
  1. SMC Swing-Break Bullish Order Blocks (BOS / CHoCH, LuxAlgo-style)
  2. Clean Impulse Bullish Order Blocks (last bearish candle before rally)
Shows clean mobile cards sorted by newest Touch Date FIRST on top.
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
    "TATACHEM", "VOLTAS", "MUTHOOTFIN", "BAJAJHLDNG", "AMBUJACEM", "ACC", "SRF",
    "KANSAINER", "SURYAROSNI", "THYROCARE", "SASKEN",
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


def find_bullish_order_blocks(
    df: pd.DataFrame,
    pivot_len: int = 3,
    lookback_days: int = 120,
    impulse_atr_mult: float = 1.2,
) -> List[Dict]:
    if len(df) < 30:
        return []

    work = df.tail(max(lookback_days + 30, 90)).copy().reset_index()
    work["ATR"] = calculate_atr(work, period=14)
    date_col = work.columns[0]
    n = len(work)

    opens = work["Open"].to_numpy(dtype=float)
    highs = work["High"].to_numpy(dtype=float)
    lows = work["Low"].to_numpy(dtype=float)
    closes = work["Close"].to_numpy(dtype=float)
    atrs = work["ATR"].to_numpy(dtype=float)

    found: Dict[int, Dict] = {}

    start_idx = max(14, n - lookback_days)
    for i in range(start_idx, n - 3):
        if np.isnan(atrs[i]) or atrs[i] <= 0:
            continue
        if closes[i] < opens[i]:
            max_high_3 = float(np.max(highs[i + 1 : i + 4]))
            max_close_3 = float(np.max(closes[i + 1 : i + 4]))
            if (max_high_3 - lows[i]) >= impulse_atr_mult * atrs[i] and max_close_3 > highs[i]:
                min_close_after = float(np.min(closes[i + 3 :]))
                if min_close_after >= lows[i] * 0.985:
                    ob_date = pd.to_datetime(work.loc[i, date_col]).strftime("%Y-%m-%d")
                    found[i] = {
                        "ob_low": round(float(lows[i]), 2),
                        "ob_high": round(float(highs[i]), 2),
                        "ob_date": ob_date,
                        "source": "Impulse OB",
                    }

    if n >= pivot_len * 2 + 10:
        swing_highs: List[Tuple[int, float]] = []
        for i in range(pivot_len, n - pivot_len):
            window = highs[i - pivot_len : i + pivot_len + 1]
            if highs[i] == np.max(window):
                swing_highs.append((i, float(highs[i])))

        for sh_idx, sh_price in swing_highs:
            break_idx = None
            for j in range(sh_idx + 1, n - 1):
                if closes[j] > sh_price:
                    break_idx = j
                    break
            if break_idx is None or break_idx <= sh_idx:
                continue

            ob_idx = sh_idx + int(np.argmin(lows[sh_idx:break_idx]))
            if opens[ob_idx] < closes[ob_idx]:
                for k in range(ob_idx - 1, max(sh_idx - 1, ob_idx - 4), -1):
                    if closes[k] < opens[k] and lows[k] <= lows[ob_idx] * 1.02:
                        ob_idx = k
                        break

            ob_low = float(lows[ob_idx])
            ob_high = float(highs[ob_idx])
            if ob_low <= 0 or (ob_high - ob_low) / ob_low > 0.15:
                continue

            if break_idx + 1 < n and float(np.min(closes[break_idx + 1 :])) < ob_low * 0.985:
                continue

            if ob_idx not in found:
                ob_date = pd.to_datetime(work.loc[ob_idx, date_col]).strftime("%Y-%m-%d")
                found[ob_idx] = {
                    "ob_low": round(ob_low, 2),
                    "ob_high": round(ob_high, 2),
                    "ob_date": ob_date,
                    "source": "SMC BOS OB",
                }

    return [found[k] for k in sorted(found.keys())]


def check_latest_pullback_touch(
    df: pd.DataFrame, ob: Dict, proximity_pct: float, recent_touch_days: int = 5
) -> Optional[Dict]:
    tail = df.tail(recent_touch_days + 2).copy().reset_index()
    date_col = tail.columns[0]
    ob_low = ob["ob_low"]
    ob_high = ob["ob_high"]

    latest = tail.iloc[-1]
    ltp = float(latest["Close"])
    latest_low = float(latest["Low"])
    latest_high = float(latest["High"])
    latest_date = pd.to_datetime(latest[date_col]).strftime("%Y-%m-%d")

    if latest_low <= ob_high and latest_high >= ob_low and ltp >= ob_low * 0.985:
        return {"status": "TOUCHING OB", "touch_date": latest_date, "dist_pct": 0.0}

    if ltp > ob_high:
        dist_pct = ((ltp - ob_high) / ob_high) * 100.0
        if dist_pct <= proximity_pct:
            return {"status": "APPROACHING OB", "touch_date": latest_date, "dist_pct": round(dist_pct, 2)}

    if recent_touch_days > 1:
        for idx in range(len(tail) - 2, max(-1, len(tail) - 1 - recent_touch_days), -1):
            row = tail.iloc[idx]
            r_low = float(row["Low"])
            r_high = float(row["High"])
            if r_low <= ob_high and r_high >= ob_low and ltp >= ob_low * 0.985:
                t_date = pd.to_datetime(row[date_col]).strftime("%Y-%m-%d")
                dist = max(0.0, ((ltp - ob_high) / ob_high) * 100.0)
                if dist <= max(proximity_pct, 3.0):
                    return {"status": "RECENT OB TOUCH", "touch_date": t_date, "dist_pct": round(dist, 2)}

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
    pivot_len: int,
    lookback_days: int,
    impulse_atr_mult: float,
    recent_touch_days: int,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    chunk_size = 100
    chunks = [symbols[i : i + chunk_size] for i in range(0, len(symbols), chunk_size)]
    progress_bar = st.progress(0, text="Scanning Daily charts for Bullish Order Blocks...")

    stats = {"loaded": len(symbols), "with_data": 0, "with_obs": 0}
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
            stats["with_data"] += 1

            rsi_series = calculate_rsi(df["Close"], period=14)
            current_rsi = float(rsi_series.iloc[-1])
            if not (rsi_min <= current_rsi <= rsi_max):
                continue

            obs = find_bullish_order_blocks(
                df,
                pivot_len=pivot_len,
                lookback_days=lookback_days,
                impulse_atr_mult=impulse_atr_mult,
            )
            if not obs:
                continue
            stats["with_obs"] += 1

            ltp = float(df["Close"].iloc[-1])
            best_match = None
            for ob in reversed(obs):
                touch = check_latest_pullback_touch(
                    df, ob, proximity_pct=proximity_pct, recent_touch_days=recent_touch_days
                )
                if touch is not None:
                    score = (touch["touch_date"], -touch["dist_pct"])
                    if best_match is None or score > best_match["_score"]:
                        best_match = {"_score": score, **touch, **ob}

            if best_match is not None:
                candidates.append(
                    {
                        "Symbol": sym,
                        "Status": best_match["status"],
                        "Touch Date": best_match["touch_date"],
                        "LTP": round(ltp, 2),
                        "OB Low": best_match["ob_low"],
                        "OB High": best_match["ob_high"],
                        "Distance": best_match["dist_pct"],
                        "RSI": round(current_rsi, 2),
                        "OB Source": best_match["source"],
                        "TradingView": f"https://www.tradingview.com/chart/?symbol=NSE:{sym}",
                    }
                )

        progress_bar.progress(
            (idx + 1) / max(len(chunks), 1),
            text=f"Scanned {min((idx + 1) * chunk_size, len(symbols))}/{len(symbols)} stocks...",
        )

    if not candidates:
        progress_bar.empty()
        return pd.DataFrame(), stats

    progress_bar.progress(1.0, text=f"Checking Market Cap for {len(candidates)} matched stocks...")
    matched_syms = [c["Symbol"] for c in candidates]
    mcap_map = fetch_market_caps_parallel(matched_syms)
    progress_bar.empty()

    final_rows: List[Dict] = []
    for c in candidates:
        mcap = mcap_map.get(c["Symbol"])
        if mcap is not None and mcap < min_mcap_cr:
            continue
        c["MCap"] = round(mcap, 0) if mcap is not None else None
        final_rows.append(c)

    if not final_rows:
        return pd.DataFrame(), stats

    result = pd.DataFrame(final_rows)
    result = result.sort_values(
        by=["Touch Date", "Distance", "MCap"],
        ascending=[False, True, False],
        na_position="last",
    ).reset_index(drop=True)
    return result, stats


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


def render_stock_card(row: pd.Series) -> None:
    status = row["Status"]
    if status == "TOUCHING OB":
        badge_bg, badge_fg = "#DCFCE7", "#166534"
    elif status == "APPROACHING OB":
        badge_bg, badge_fg = "#FEF3C7", "#92400E"
    else:
        badge_bg, badge_fg = "#EDE9FE", "#5B21B6"

    mcap_text = f"₹{int(row['MCap']):,} Cr" if pd.notna(row["MCap"]) else "N/A"
    dist_text = "Inside OB" if row["Distance"] == 0 else f"{row['Distance']:.2f}% away"

    st.markdown(
        f"""
        <div style="
            background:#ffffff;
            border:1px solid #e5e7eb;
            border-radius:14px;
            padding:14px 16px;
            margin-bottom:12px;
            box-shadow:0 1px 3px rgba(0,0,0,0.06);
        ">
          <div style="display:flex; justify-content:space-between; align-items:center;">
            <span style="font-size:20px; font-weight:800; color:#1d4ed8;">{row['Symbol']}</span>
            <span style="font-size:19px; font-weight:700; color:#111827;">₹{row['LTP']:.2f}</span>
          </div>
          <div style="margin-top:8px; display:flex; flex-wrap:wrap; gap:8px; align-items:center;">
            <span style="background:#eff6ff; color:#1e40af; padding:4px 10px; border-radius:8px; font-size:13px; font-weight:600;">
              OB: ₹{row['OB Low']} – ₹{row['OB High']}
            </span>
            <span style="background:{badge_bg}; color:{badge_fg}; padding:4px 9px; border-radius:8px; font-size:12px; font-weight:700;">
              {status}
            </span>
            <span style="background:#f3f4f6; color:#374151; padding:4px 9px; border-radius:8px; font-size:12px; font-weight:600;">
              RSI: {row['RSI']:.1f}
            </span>
          </div>
          <div style="margin-top:8px; display:flex; justify-content:space-between; font-size:12px; color:#6b7280;">
            <span>{dist_text} • MCap: {mcap_text}</span>
            <span><strong style="color:#111827;">{row['Touch Date']}</strong></span>
          </div>
          <div style="margin-top:10px;">
            <a href="{row['TradingView']}" target="_blank" style="
                display:block;
                text-align:center;
                background:#111827;
                color:#ffffff;
                text-decoration:none;
                font-weight:700;
                font-size:14px;
                padding:9px 12px;
                border-radius:10px;
            ">TV — Open TradingView Chart ↗</a>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.set_page_config(
    page_title="Daily Bullish OB Scanner (SMC)",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Daily Bullish OB Scanner (SMC)")
st.caption(
    "Combined SMC + Impulse Daily Bullish Order Blocks • "
    "Newest Touch Date FIRST • MCap ≥ ₹1,000 Cr • Pure OB Mode"
)

if "seen_alerts" not in st.session_state:
    st.session_state.seen_alerts = set()

with st.sidebar:
    st.header("Stock Universe")
    universe_choice = st.selectbox("Which stocks to scan?", list(NSE_URLS.keys()), index=0)
    uploaded = st.file_uploader("Or upload custom CSV (Chartink / NSE)", type=["csv"])
    custom_text = st.text_area("Extra symbols (comma-separated)", placeholder="e.g. VOEPL, SUZLON, IREDA")

    st.divider()
    st.header("OB & RSI Filters")
    min_mcap_cr = st.number_input("Min Market Cap (₹ Cr)", value=1000, min_value=100, step=100)
    rsi_min, rsi_max = st.slider("Daily RSI (14) Filter (0-100 = All OBs)", 0.0, 100.0, (0.0, 100.0), step=1.0)
    proximity_pct = st.slider("Early Alert Buffer (% above OB)", 0.1, 5.0, 2.0, step=0.1)
    impulse_atr_mult = st.slider("Impulse OB Strength (× ATR)", 0.8, 3.0, 1.2, step=0.1)
    pivot_len = st.slider("SMC Pivot Strength (3 = Internal OB)", 2, 10, 3, step=1)
    lookback_days = st.slider("OB Lookback (Trading Days)", 40, 150, 120, step=10)
    recent_touch_days = st.slider("Show Touches Within Last N Days", 1, 7, 5, step=1)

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
        f"**Auto-Refresh:** Every {refresh_mins} min"
    )

if source_mode == "fallback":
    st.warning(
        "NSE live list temporarily blocked—scanning built-in "
        f"{len(symbols)} liquid stocks. You can upload Nifty 500 CSV from the sidebar anytime."
    )

result_df, stats = run_scan(
    symbols=symbols,
    min_mcap_cr=float(min_mcap_cr),
    rsi_min=float(rsi_min),
    rsi_max=float(rsi_max),
    proximity_pct=float(proximity_pct),
    pivot_len=int(pivot_len),
    lookback_days=int(lookback_days),
    impulse_atr_mult=float(impulse_atr_mult),
    recent_touch_days=int(recent_touch_days),
)

now_str = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
st.caption(
    f"Last updated: **{now_str}** • Loaded: `{stats['loaded']}` | "
    f"With Price Data: `{stats['with_data']}` | With Active OBs: `{stats['with_obs']}`"
)

if result_df.empty:
    st.info(
        "Abhi koi stock is Bullish OB criteria se match nahi hua. "
        "Agar 'With Price Data' 0 dikh raha hai to Yahoo Finance temporarily busy hai—1 min baad Refresh dabayein."
    )
else:
    touching_count = int((result_df["Status"] == "TOUCHING OB").sum())
    approaching_count = int((result_df["Status"] == "APPROACHING OB").sum())

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Matches", len(result_df))
    m2.metric("Touching OB Now", touching_count)
    m3.metric("Approaching OB", approaching_count)

    current_keys = {f"{r['Symbol']}_{r['Touch Date']}_{r['Status']}" for _, r in result_df.iterrows()}
    new_keys = current_keys - st.session_state.seen_alerts
    if new_keys:
        new_syms = sorted({k.split("_")[0] for k in new_keys})
        st.warning(f"🔔 New Alert: **{', '.join(new_syms)}**")
        if sound_alert:
            play_alert_beep()
    st.session_state.seen_alerts = current_keys

    for _, row in result_df.iterrows():
        render_stock_card(row)

st.caption(
    "⚠️ Note: Yahoo Finance data thoda delayed ho sakta hai. Trade lene se pehle "
    "TradingView chart par khud confirm zaroor karein."
)

if auto_refresh and not manual_refresh:
    time.sleep(refresh_mins * 60)
    st.rerun()
