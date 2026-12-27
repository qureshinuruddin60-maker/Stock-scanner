"""
Separate NSE / BSE Daily Bullish Order Block Scanner
----------------------------------------------------
- Radio switch at top: scan NSE OR BSE separately (fast & hang-free!)
- NSE modes: Nifty Total Market (~750), Nifty 500 (~500), ALL NSE Equities (~2,000+)
- BSE mode: built-in BSE-only starter list (incl. VOEPL.BO) + BSE CSV upload + extra .BO symbols
- Pure LuxAlgo-style SMC Bullish Order Blocks (BOS / CHoCH, unmitigated)
- Cached scan so Search box filters INSTANTLY without reloading
- Clean mobile cards with NSE/BSE tag + TradingView chart button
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

NSE_UNIVERSE_URLS = {
    "Nifty Total Market (~750 NSE stocks - Recommended)": "https://archives.nseindia.com/content/indices/ind_niftytotalmarket_list.csv",
    "Nifty 500 (~500 NSE stocks - Fast)": "https://archives.nseindia.com/content/indices/ind_nifty500list.csv",
    "ALL NSE Equities (~2,000+ stocks - Takes 2-4 min)": "https://archives.nseindia.com/content/equities/EQUITY_L.csv",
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
    "SRF", "KANSAINER", "SURYAROSNI", "THYROCARE", "SASKEN",
]

EXTRA_NSE_TICKERS: List[str] = [
    "SRF.NS", "KANSAINER.NS", "SURYAROSNI.NS", "THYROCARE.NS", "SASKEN.NS", "GODREJCP.NS",
]

DEFAULT_BSE_TICKERS: List[str] = [
    "VOEPL.BO",
    "HDFCBANK.BO", "ICICIBANK.BO", "SBIN.BO", "RELIANCE.BO", "TCS.BO", "INFY.BO",
    "KOTAKBANK.BO", "AXISBANK.BO", "LT.BO", "ITC.BO", "HINDUNILVR.BO",
    "GODREJCP.BO", "SRF.BO", "KANSAINER.BO", "SURYAROSNI.BO", "THYROCARE.BO", "SASKEN.BO",
    "PNB.BO", "BANKBARODA.BO", "CANBK.BO", "UNIONBANK.BO", "INDUSINDBK.BO",
    "FEDERALBNK.BO", "IDFCFIRSTB.BO", "RBLBANK.BO", "YESBANK.BO", "BANDHANBNK.BO",
]


def normalize_ticker(raw: str, default_suffix: str = ".NS") -> Optional[str]:
    s = str(raw).strip().upper()
    if not s or s in ("SYMBOL", "NSECODE", "TICKER", "STOCK", "SECURITY ID"):
        return None
    if s.startswith("BSE:"):
        return f"{s.replace('BSE:', '').strip()}.BO"
    if s.startswith("NSE:"):
        return f"{s.replace('NSE:', '').strip()}.NS"
    if s.endswith(".NS") or s.endswith(".BO"):
        return s
    return f"{s}{default_suffix}"


def ticker_display(yf_ticker: str) -> Tuple[str, str]:
    if yf_ticker.endswith(".BO"):
        return yf_ticker[:-3], "BSE"
    if yf_ticker.endswith(".NS"):
        return yf_ticker[:-3], "NSE"
    return yf_ticker, "NSE"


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
        with urllib.request.urlopen(req, timeout=20) as resp:
            text = resp.read().decode("utf-8", errors="ignore")
        df = pd.read_csv(io.StringIO(text))
        series_col = next((c for c in df.columns if c.strip().lower() == "series"), None)
        if series_col is not None:
            df = df[df[series_col].astype(str).str.strip().str.upper() == "EQ"]
        for col in df.columns:
            if col.strip().lower() in ("symbol", "nsecode", "ticker"):
                syms = df[col].dropna().astype(str).str.strip().str.upper()
                clean = sorted({f"{s}.NS" for s in syms if s and s != "SYMBOL"})
                if len(clean) >= 100:
                    return clean, "live"
    except Exception:
        pass
    return [f"{s}.NS" for s in FALLBACK_NSE_SYMBOLS], "fallback"


def calculate_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(100.0).where(avg_loss != 0, 100.0)


def find_bullish_order_blocks(
    df: pd.DataFrame,
    pivot_len: int = 3,
    lookback_days: int = 120,
    min_rally_pct: float = 4.0,
) -> List[Dict]:
    if len(df) < max(pivot_len * 2 + 10, 35):
        return []

    work = df.tail(max(lookback_days + 40, 120)).copy().reset_index()
    date_col = work.columns[0]
    n = len(work)

    opens = work["Open"].to_numpy(dtype=float)
    highs = work["High"].to_numpy(dtype=float)
    lows = work["Low"].to_numpy(dtype=float)
    closes = work["Close"].to_numpy(dtype=float)

    swing_highs: List[Tuple[int, float]] = []
    for i in range(pivot_len, n - pivot_len):
        window = highs[i - pivot_len : i + pivot_len + 1]
        if highs[i] == np.max(window):
            swing_highs.append((i, float(highs[i])))

    found: Dict[int, Dict] = {}
    for sh_idx, sh_price in swing_highs:
        break_idx = None
        for j in range(sh_idx + 1, n - 2):
            if closes[j] > sh_price:
                break_idx = j
                break
        if break_idx is None or break_idx <= sh_idx:
            continue

        ob_idx = sh_idx + int(np.argmin(lows[sh_idx:break_idx]))
        if opens[ob_idx] < closes[ob_idx]:
            for k in range(ob_idx - 1, max(sh_idx - 1, ob_idx - 4), -1):
                if closes[k] < opens[k] and lows[k] <= lows[ob_idx] * 1.015:
                    ob_idx = k
                    break

        ob_low = float(lows[ob_idx])
        ob_high = float(highs[ob_idx])
        if ob_low <= 0 or (ob_high - ob_low) / ob_low > 0.12:
            continue

        if float(np.max(highs[break_idx:])) < ob_high * (1.0 + min_rally_pct / 100.0):
            continue

        if break_idx + 1 < n and float(np.min(closes[break_idx + 1 :])) < ob_low:
            continue

        ob_date = pd.to_datetime(work.loc[ob_idx, date_col]).strftime("%Y-%m-%d")
        found[ob_idx] = {
            "ob_low": round(ob_low, 2),
            "ob_high": round(ob_high, 2),
            "ob_date": ob_date,
        }

    return [found[k] for k in sorted(found.keys())][-3:]


def check_latest_pullback_touch(
    df: pd.DataFrame, ob: Dict, proximity_pct: float, recent_touch_days: int = 3
) -> Optional[Dict]:
    tail = df.tail(recent_touch_days + 2).copy().reset_index()
    date_col = tail.columns[0]
    ob_low = ob["ob_low"]
    ob_high = ob["ob_high"]

    latest = tail.iloc[-1]
    ltp = float(latest["Close"])
    latest_low = float(latest["Low"])
    latest_date = pd.to_datetime(latest[date_col]).strftime("%Y-%m-%d")

    if ltp < ob_low:
        return None

    if (ob_low <= ltp <= ob_high) or (latest_low <= ob_high and ltp >= ob_low and ltp <= ob_high * 1.015):
        return {"status": "TOUCHING OB", "touch_date": latest_date, "dist_pct": 0.0}

    if ltp > ob_high:
        dist_pct = ((ltp - ob_high) / ob_high) * 100.0
        if dist_pct <= proximity_pct:
            return {"status": "APPROACHING OB", "touch_date": latest_date, "dist_pct": round(dist_pct, 2)}

    return None


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def get_market_cap_cr(yf_ticker: str) -> Optional[float]:
    ticker = yf.Ticker(yf_ticker)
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


def fetch_market_caps_parallel(yf_tickers: List[str], max_workers: int = 8) -> Dict[str, Optional[float]]:
    caps: Dict[str, Optional[float]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {executor.submit(get_market_cap_cr, t): t for t in yf_tickers}
        for fut in as_completed(future_map):
            t = future_map[fut]
            try:
                caps[t] = fut.result()
            except Exception:
                caps[t] = None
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


@st.cache_data(ttl=900, show_spinner=False)
def run_scan_cached(
    mode: str,
    tickers_tuple: Tuple[str, ...],
    min_mcap_cr: float,
    rsi_min: float,
    rsi_max: float,
    proximity_pct: float,
    pivot_len: int,
    lookback_days: int,
    min_rally_pct: float,
    recent_touch_days: int,
) -> Tuple[pd.DataFrame, Dict[str, int], str]:
    tickers = list(tickers_tuple)
    chunk_size = 100
    chunks = [tickers[i : i + chunk_size] for i in range(0, len(tickers), chunk_size)]
    progress_bar = st.progress(0, text=f"[{mode}] Scanning 0/{len(tickers)} stocks...")

    stats = {"loaded": len(tickers), "with_data": 0, "with_obs": 0}
    candidates: List[Dict] = []

    for idx, chunk in enumerate(chunks):
        try:
            batch_df = yf.download(
                tickers=chunk,
                period="6mo",
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                progress=False,
                threads=True,
            )
        except Exception:
            batch_df = None

        single = len(chunk) == 1
        for yf_ticker in chunk:
            df = extract_symbol_df(batch_df, yf_ticker, single=single)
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
                min_rally_pct=min_rally_pct,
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
                sym, exch = ticker_display(yf_ticker)
                candidates.append(
                    {
                        "Ticker": yf_ticker,
                        "Symbol": sym,
                        "Exchange": exch,
                        "Status": best_match["status"],
                        "Touch Date": best_match["touch_date"],
                        "LTP": round(ltp, 2),
                        "OB Low": best_match["ob_low"],
                        "OB High": best_match["ob_high"],
                        "Distance": best_match["dist_pct"],
                        "RSI": round(current_rsi, 2),
                        "TradingView": f"https://www.tradingview.com/chart/?symbol={exch}:{sym}",
                    }
                )

        progress_bar.progress(
            (idx + 1) / max(len(chunks), 1),
            text=f"[{mode}] Scanned {min((idx + 1) * chunk_size, len(tickers))}/{len(tickers)} stocks...",
        )

    now_str = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if not candidates:
        progress_bar.empty()
        return pd.DataFrame(), stats, now_str

    progress_bar.progress(1.0, text=f"[{mode}] Checking Market Cap for {len(candidates)} matches...")
    mcap_map = fetch_market_caps_parallel([c["Ticker"] for c in candidates])
    progress_bar.empty()

    final_rows: List[Dict] = []
    for c in candidates:
        mcap = mcap_map.get(c["Ticker"])
        if mcap is not None and mcap < min_mcap_cr:
            continue
        c["MCap"] = round(mcap, 0) if mcap is not None else None
        final_rows.append(c)

    if not final_rows:
        return pd.DataFrame(), stats, now_str

    result = pd.DataFrame(final_rows)
    result = result.sort_values(
        by=["Touch Date", "Distance", "MCap"],
        ascending=[False, True, False],
        na_position="last",
    ).reset_index(drop=True)
    return result, stats, now_str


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


def parse_uploaded_symbols(uploaded_file, default_suffix: str) -> List[str]:
    try:
        df = pd.read_csv(uploaded_file)
        for col in df.columns:
            if col.strip().lower() in ("symbol", "nsecode", "ticker", "stock", "security id"):
                raw_list = df[col].dropna().astype(str).tolist()
                out = [t for r in raw_list if (t := normalize_ticker(r, default_suffix=default_suffix))]
                return sorted(set(out))
    except Exception:
        pass
    return []


def render_stock_card(row: pd.Series) -> None:
    status = row["Status"]
    if status == "TOUCHING OB":
        badge_bg, badge_fg = "#DCFCE7", "#166534"
    else:
        badge_bg, badge_fg = "#FEF3C7", "#92400E"

    mcap_text = f"₹{int(row['MCap']):,} Cr" if pd.notna(row["MCap"]) else "N/A"
    dist_text = "Inside OB" if row["Distance"] == 0 else f"{row['Distance']:.2f}% away"
    exch = row.get("Exchange", "NSE")
    exch_color = "#1d4ed8" if exch == "NSE" else "#9333ea"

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
          <div style="display:flex; justify-content:space-between; font-size:11px; color:#6b7280; margin-top:2px;">
            <span>Daily Bullish OB</span>
            <span style="font-weight:800; color:{exch_color};">{exch}</span>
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
            ">TV — Open {exch} Chart ↗</a>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.set_page_config(
    page_title="NSE / BSE Separate OB Scanner",
    page_icon="📈",
    layout="wide",
)

st.title("📈 NSE / BSE Separate OB Scanner")
st.caption("Choose NSE OR BSE below • Instant Search • MCap ≥ ₹1,000 Cr • Pure SMC Bullish OB")

selected_market = st.radio(
    "Choose Market to Scan:",
    ["NSE Scanner", "BSE Scanner"],
    horizontal=True,
)
mode = "NSE" if "NSE" in selected_market else "BSE"
default_suffix = ".NS" if mode == "NSE" else ".BO"

if "seen_alerts" not in st.session_state:
    st.session_state.seen_alerts = set()

with st.sidebar:
    st.header(f"{mode} Stock List")
    if mode == "NSE":
        universe_choice = st.selectbox("NSE List", list(NSE_UNIVERSE_URLS.keys()), index=0)
        uploaded = st.file_uploader("Or upload NSE CSV", type=["csv"], key="nse_csv")
        custom_text = st.text_area(
            "Extra NSE symbols (comma-separated)",
            placeholder="e.g. SUZLON, IREDA, TATAMOTORS",
            key="nse_extra",
        )
    else:
        st.info("Built-in BSE list me VOEPL.BO + major BSE stocks included hain. Poori BSE list ke liye CSV upload karein.")
        uploaded = st.file_uploader("Upload BSE CSV (Security Id / Symbol)", type=["csv"], key="bse_csv")
        custom_text = st.text_area(
            "Extra BSE symbols (comma-separated)",
            placeholder="e.g. VOEPL, RELIANCE, 543210",
            key="bse_extra",
        )

    st.divider()
    st.header("OB & RSI Filters")
    min_mcap_cr = st.number_input("Min Market Cap (₹ Cr)", value=1000, min_value=0, step=100)
    rsi_min, rsi_max = st.slider("Daily RSI (14) Filter (0-100 = All OBs)", 0.0, 100.0, (0.0, 100.0), step=1.0)
    proximity_pct = st.slider("Early Alert Buffer (% above OB)", 0.1, 5.0, 2.0, step=0.1)
    pivot_len = st.slider("SMC Pivot Strength (3 = More OBs, 4 = Strict)", 2, 8, 3, step=1)
    min_rally_pct = st.slider("Min Rally Above OB (%)", 2.0, 10.0, 4.0, step=0.5)
    lookback_days = st.slider("OB Lookback (Trading Days)", 40, 150, 120, step=10)
    recent_touch_days = st.slider("Show Touches Within Last N Days", 1, 7, 3, step=1)

    st.divider()
    st.header("Auto-Refresh & Alert")
    auto_refresh = st.checkbox("Enable Auto-Refresh", value=True)
    refresh_mins = st.selectbox("Refresh Interval (minutes)", [5, 10, 15, 30], index=2)
    sound_alert = st.checkbox("Play Sound on New Match", value=True)

if mode == "NSE":
    tickers, source_mode = load_nse_universe(NSE_UNIVERSE_URLS[universe_choice])
    tickers = sorted(set(tickers + EXTRA_NSE_TICKERS))
else:
    tickers = sorted(set(DEFAULT_BSE_TICKERS))
    source_mode = "bse_default"

if uploaded is not None:
    uploaded_tickers = parse_uploaded_symbols(uploaded, default_suffix=default_suffix)
    if uploaded_tickers:
        tickers = uploaded_tickers
        source_mode = "csv"
        st.sidebar.success(f"Loaded {len(uploaded_tickers)} {mode} symbols from CSV.")
    else:
        st.sidebar.error("CSV must contain 'Symbol', 'NSECode', or 'Security Id' column.")

if custom_text.strip():
    extra = [t for raw in custom_text.split(",") if (t := normalize_ticker(raw, default_suffix=default_suffix))]
    tickers = sorted(set(tickers + extra))

col_btn, col_info = st.columns([1, 4])
with col_btn:
    manual_refresh = st.button(f"🔄 Refresh {mode}", type="primary", use_container_width=True)
with col_info:
    st.write(
        f"**Scanning ({mode}):** `{len(tickers)}` stocks | "
        f"**MCap ≥** ₹{min_mcap_cr:,} Cr | "
        f"**RSI:** {rsi_min:.0f}–{rsi_max:.0f} | "
        f"**Auto-Refresh:** Every {refresh_mins} min"
    )

if manual_refresh:
    run_scan_cached.clear()

if source_mode == "fallback":
    st.warning(
        f"NSE live list temporarily busy—scanning built-in {len(tickers)} stocks."
    )

result_df, stats, now_str = run_scan_cached(
    mode=mode,
    tickers_tuple=tuple(tickers),
    min_mcap_cr=float(min_mcap_cr),
    rsi_min=float(rsi_min),
    rsi_max=float(rsi_max),
    proximity_pct=float(proximity_pct),
    pivot_len=int(pivot_len),
    lookback_days=int(lookback_days),
    min_rally_pct=float(min_rally_pct),
    recent_touch_days=int(recent_touch_days),
)

st.caption(
    f"Mode: **{mode}** • Last updated: **{now_str}** • Loaded: `{stats['loaded']}` | "
    f"With Price Data: `{stats['with_data']}` | With Active OBs: `{stats['with_obs']}`"
)

search_query = st.text_input(
    f"🔍 Search {mode} stock symbol",
    placeholder="e.g. VOEPL, GODREJCP, SRF, KANSAINER, HDFCBANK...",
).strip().upper()

if result_df.empty:
    st.info(
        f"Abhi koi {mode} stock is Bullish OB criteria se match nahi hua. "
        "Sidebar se CSV upload kar sakte hain ya 1 min baad Refresh dabayein."
    )
else:
    touching_count = int((result_df["Status"] == "TOUCHING OB").sum())
    approaching_count = int((result_df["Status"] == "APPROACHING OB").sum())

    m1, m2, m3 = st.columns(3)
    m1.metric(f"{mode} Matches", len(result_df))
    m2.metric("Touching OB Now", touching_count)
    m3.metric("Approaching OB", approaching_count)

    current_keys = {f"{mode}_{r['Symbol']}_{r['Touch Date']}_{r['Status']}" for _, r in result_df.iterrows()}
    new_keys = current_keys - st.session_state.seen_alerts
    if new_keys:
        new_syms = sorted({k.split("_")[1] for k in new_keys})
        st.warning(f"🔔 New {mode} Alert: **{', '.join(new_syms[:40])}{'...' if len(new_syms) > 40 else ''}**")
        if sound_alert:
            play_alert_beep()
    st.session_state.seen_alerts = st.session_state.seen_alerts | current_keys

    display_df = result_df
    if search_query:
        display_df = result_df[result_df["Symbol"].str.contains(search_query, na=False)]
        if display_df.empty:
            st.warning(f"'{search_query}' abhi is {mode} OB list me nahi mila.")

    for _, row in display_df.iterrows():
        render_stock_card(row)

st.caption(
    "⚠️ Note: Yahoo Finance free data thoda delayed ho sakta hai. Trade lene se pehle "
    "TradingView chart par khud confirm zaroor karein."
)

if auto_refresh and not manual_refresh:
    time.sleep(refresh_mins * 60)
    run_scan_cached.clear()
    st.rerun()

