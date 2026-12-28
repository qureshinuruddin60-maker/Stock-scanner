"""
Fixed NSE Daily SMC Bullish Order Block Scanner
-----------------------------------------------
Fixes over the old scanner:
  1. Loads ALL NSE equities (EQUITY_L.csv, ~2,000+ stocks) by default.
  2. RSI filter is OFF by default (matches Capsule Academy Daily Vision).
  3. Adds optional 'Above 200 EMA' filter (OFF by default).
  4. Looser, accurate Daily Bullish OB detection (pivot=3, 180d lookback, up to 20% zone).
  5. Instant live single-stock checker in the search box (works even if full scan is slow).
"""

from __future__ import annotations

import datetime as dt
import io
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

NSE_URLS = {
    "ALL NSE Equities (~2,000+ stocks)": "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
    "Nifty Total Market (~750 stocks)": "https://nsearchives.nseindia.com/content/indices/ind_niftytotalmarket_list.csv",
    "Nifty 500 (~500 stocks)": "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
}

FALLBACK_NSE_SYMBOLS: List[str] = [
    "SHRINGARMS", "KARAMTARA", "FERMENTA", "RELIANCE", "TCS", "HDFCBANK",
    "ICICIBANK", "BHARTIARTL", "INFY", "SBIN", "LT", "ITC", "HINDUNILVR",
    "KOTAKBANK", "AXISBANK", "BAJFINANCE", "MARUTI", "SUNPHARMA", "TITAN",
    "HCLTECH", "NTPC", "ONGC", "ADANIENT", "ADANIPORTS", "POWERGRID",
    "COALINDIA", "TATASTEEL", "JSWSTEEL", "M&M", "BAJAJFINSV", "ASIANPAINT",
    "WIPRO", "TECHM", "DRREDDY", "CIPLA", "APOLLOHOSP", "DIVISLAB",
    "EICHERMOT", "HEROMOTOCO", "BAJAJ-AUTO", "GRASIM", "HINDALCO",
    "INDUSINDBK", "BRITANNIA", "TATACONSUM", "SBILIFE", "HDFCLIFE", "BPCL",
    "IOC", "TRENT", "BEL", "HAL", "VEDL", "DLF", "CHOLAFIN", "TVSMOTOR",
    "PIDILITIND", "HAVELLS", "SIEMENS", "ABB", "GODREJCP", "DABUR", "MARICO",
    "COLPAL", "PNB", "BANKBARODA", "CANBK", "UNIONBANK", "INDHOTEL", "LUPIN",
    "AUROPHARMA", "TORNTPHARM", "BIOCON", "GAIL", "PFC", "RECLTD", "IRCTC",
    "IRFC", "RVNL", "BHEL", "SAIL", "NMDC", "HINDPETRO", "TATAPOWER",
    "JINDALSTEL", "ADANIPOWER", "ADANIGREEN", "POLYCAB", "DIXON", "PERSISTENT",
    "COFORGE", "MPHASIS", "TATACHEM", "VOLTAS", "MUTHOOTFIN", "SRF",
]


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def load_nse_universe(url: str) -> Tuple[List[str], str]:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
        ),
        "Accept": "text/csv,application/xhtml+xml,*/*",
        "Referer": "https://www.nseindia.com/",
    }
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=20) as resp:
            text = resp.read().decode("utf-8", errors="ignore")
        df = pd.read_csv(io.StringIO(text))
        df.columns = [str(c).strip().upper() for c in df.columns]

        sym_col = None
        for candidate in ("SYMBOL", "NSECODE", "TICKER"):
            if candidate in df.columns:
                sym_col = candidate
                break

        if sym_col is not None:
            if "SERIES" in df.columns:
                eq_only = df[df["SERIES"].astype(str).str.strip().str.upper() == "EQ"]
                if not eq_only.empty:
                    df = eq_only
            syms = df[sym_col].dropna().astype(str).str.strip().str.upper()
            clean = sorted(set(s for s in syms if s and s != "SYMBOL"))
            if len(clean) >= 100:
                return clean, "live"
    except Exception:
        pass
    return sorted(set(FALLBACK_NSE_SYMBOLS)), "fallback"


def calculate_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(100.0).where(avg_loss != 0, 100.0)


def find_smc_bullish_order_blocks(
    df: pd.DataFrame,
    pivot_len: int = 3,
    lookback_days: int = 180,
    max_ob_width_pct: float = 20.0,
) -> List[Dict]:
    if len(df) < max(pivot_len * 2 + 5, 25):
        return []

    work = df.tail(max(lookback_days + 40, 180)).copy().reset_index()
    date_col = work.columns[0]
    n = len(work)

    highs = work["High"].to_numpy(dtype=float)
    lows = work["Low"].to_numpy(dtype=float)
    opens = work["Open"].to_numpy(dtype=float)
    closes = work["Close"].to_numpy(dtype=float)

    swing_highs: List[Tuple[int, float]] = []
    for i in range(pivot_len, n - pivot_len):
        window = highs[i - pivot_len : i + pivot_len + 1]
        if highs[i] == np.max(window):
            swing_highs.append((i, highs[i]))

    order_blocks: List[Dict] = []
    used_indices = set()

    for sh_idx, sh_price in swing_highs:
        break_idx = None
        for j in range(sh_idx + 1, n - 1):
            if closes[j] > sh_price:
                break_idx = j
                break
        if break_idx is None:
            continue

        leg_lows = lows[sh_idx:break_idx]
        if len(leg_lows) == 0:
            continue
        ob_idx = sh_idx + int(np.argmin(leg_lows))

        if opens[ob_idx] < closes[ob_idx]:
            for k in range(ob_idx - 1, max(sh_idx - 1, ob_idx - 5), -1):
                if closes[k] < opens[k] and lows[k] <= lows[ob_idx] * 1.02:
                    ob_idx = k
                    break

        if ob_idx in used_indices:
            continue
        used_indices.add(ob_idx)

        ob_low = float(lows[ob_idx])
        ob_high = float(highs[ob_idx])

        if ob_low <= 0 or ((ob_high - ob_low) / ob_low) * 100.0 > max_ob_width_pct:
            continue

        if break_idx + 1 < n:
            min_close_after = float(np.min(closes[break_idx + 1 :]))
            if min_close_after < ob_low * 0.985:
                continue

        max_high_after = float(np.max(highs[break_idx:]))
        if max_high_after < ob_high * 1.01:
            continue

        ob_date = pd.to_datetime(work.loc[ob_idx, date_col]).strftime("%Y-%m-%d")
        order_blocks.append(
            {
                "ob_low": round(ob_low, 2),
                "ob_high": round(ob_high, 2),
                "ob_date": ob_date,
            }
        )

    return order_blocks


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

    if latest_low <= ob_high * 1.005 and latest_high >= ob_low * 0.995 and ltp >= ob_low * 0.985:
        return {"status": "TOUCHING OB", "touch_date": latest_date, "dist_pct": 0.0}

    if ltp > ob_high:
        dist_pct = ((ltp - ob_high) / ob_high) * 100.0
        if dist_pct <= proximity_pct:
            return {"status": "APPROACHING OB", "touch_date": latest_date, "dist_pct": round(dist_pct, 2)}

    for idx in range(len(tail) - 2, max(-1, len(tail) - 1 - recent_touch_days), -1):
        row = tail.iloc[idx]
        r_low = float(row["Low"])
        r_high = float(row["High"])
        if r_low <= ob_high * 1.005 and r_high >= ob_low * 0.995 and ltp >= ob_low * 0.985:
            t_date = pd.to_datetime(row[date_col]).strftime("%Y-%m-%d")
            dist = max(0.0, ((ltp - ob_high) / ob_high) * 100.0)
            if dist <= max(proximity_pct, 3.5):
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


def extract_symbol_df(batch_df: pd.DataFrame, ticker: str) -> Optional[pd.DataFrame]:
    if batch_df is None or batch_df.empty:
        return None
    try:
        if isinstance(batch_df.columns, pd.MultiIndex):
            if ticker in batch_df.columns.get_level_values(0):
                sub = batch_df[ticker].copy()
            elif ticker in batch_df.columns.get_level_values(-1):
                sub = batch_df.xs(ticker, axis=1, level=-1).copy()
            else:
                return None
        else:
            sub = batch_df.copy()
        sub = sub.dropna(subset=["Open", "High", "Low", "Close"])
        return sub if not sub.empty else None
    except Exception:
        return None


def analyze_single_symbol(
    sym: str,
    df: pd.DataFrame,
    above_200ema: bool,
    use_rsi: bool,
    rsi_min: float,
    rsi_max: float,
    proximity_pct: float,
    pivot_len: int,
    lookback_days: int,
    recent_touch_days: int,
    ignore_touch_filter: bool = False,
) -> Optional[Dict]:
    if df is None or len(df) < 25:
        return None

    close = df["Close"].astype(float)
    ltp = float(close.iloc[-1])
    ema200 = float(close.ewm(span=200, adjust=False).mean().iloc[-1]) if len(close) >= 50 else np.nan

    if above_200ema and pd.notna(ema200) and ltp < ema200:
        return None

    rsi_val = float(calculate_rsi(close, 14).iloc[-1])
    if use_rsi and not (rsi_min <= rsi_val <= rsi_max):
        return None

    obs = find_smc_bullish_order_blocks(df, pivot_len=pivot_len, lookback_days=lookback_days)
    if not obs:
        return None

    best_match = None
    for ob in reversed(obs):
        touch = check_latest_pullback_touch(
            df, ob, proximity_pct=proximity_pct, recent_touch_days=recent_touch_days
        )
        if touch is not None:
            score = (touch["touch_date"], -touch["dist_pct"])
            if best_match is None or score > best_match["_score"]:
                best_match = {"_score": score, **touch, **ob}

    if best_match is None and ignore_touch_filter:
        ob = obs[-1]
        dist = ((ltp - ob["ob_high"]) / ob["ob_high"]) * 100.0 if ob["ob_high"] > 0 else 0.0
        best_match = {
            "status": "NEAREST OB",
            "touch_date": ob["ob_date"],
            "dist_pct": round(dist, 2),
            **ob,
        }

    if best_match is None:
        return None

    return {
        "Symbol": sym,
        "Status": best_match["status"],
        "Touch Date": best_match["touch_date"],
        "LTP": round(ltp, 2),
        "OB Low": best_match["ob_low"],
        "OB High": best_match["ob_high"],
        "Distance": best_match["dist_pct"],
        "RSI": round(rsi_val, 1),
        "EMA200": round(ema200, 2) if pd.notna(ema200) else None,
        "OB Formed": best_match["ob_date"],
        "TradingView": f"https://www.tradingview.com/chart/?symbol=NSE:{sym}",
    }


def check_live_symbol(
    sym: str,
    pivot_len: int,
    lookback_days: int,
    proximity_pct: float,
    recent_touch_days: int,
) -> Optional[Dict]:
    sym = sym.strip().upper().replace(".NS", "")
    try:
        df = yf.download(
            tickers=f"{sym}.NS",
            period="1y",
            interval="1d",
            auto_adjust=True,
            progress=False,
        )
        df = extract_symbol_df(df, f"{sym}.NS")
        if df is None:
            return None
        res = analyze_single_symbol(
            sym=sym,
            df=df,
            above_200ema=False,
            use_rsi=False,
            rsi_min=0,
            rsi_max=100,
            proximity_pct=proximity_pct,
            pivot_len=pivot_len,
            lookback_days=lookback_days,
            recent_touch_days=recent_touch_days,
            ignore_touch_filter=True,
        )
        if res is not None:
            mcap = get_market_cap_cr(sym)
            res["MCap"] = round(mcap, 0) if mcap is not None else None
        return res
    except Exception:
        return None


@st.cache_data(ttl=15 * 60, show_spinner=False)
def run_full_scan(
    symbols: Tuple[str, ...],
    min_mcap_cr: float,
    above_200ema: bool,
    use_rsi: bool,
    rsi_min: float,
    rsi_max: float,
    proximity_pct: float,
    pivot_len: int,
    lookback_days: int,
    recent_touch_days: int,
) -> pd.DataFrame:
    chunk_size = 80
    sym_list = list(symbols)
    chunks = [sym_list[i : i + chunk_size] for i in range(0, len(sym_list), chunk_size)]
    progress = st.progress(0, text=f"Scanning {len(sym_list)} NSE stocks...")

    candidates: List[Dict] = []
    for idx, chunk in enumerate(chunks):
        tickers = [f"{s}.NS" for s in chunk]
        try:
            batch_df = yf.download(
                tickers=tickers,
                period="1y",
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                progress=False,
                threads=True,
            )
        except Exception:
            batch_df = None

        for sym in chunk:
            df = extract_symbol_df(batch_df, f"{sym}.NS")
            row = analyze_single_symbol(
                sym=sym,
                df=df,
                above_200ema=above_200ema,
                use_rsi=use_rsi,
                rsi_min=rsi_min,
                rsi_max=rsi_max,
                proximity_pct=proximity_pct,
                pivot_len=pivot_len,
                lookback_days=lookback_days,
                recent_touch_days=recent_touch_days,
                ignore_touch_filter=False,
            )
            if row is not None:
                candidates.append(row)

        progress.progress(
            (idx + 1) / max(len(chunks), 1),
            text=f"Scanned {min((idx + 1) * chunk_size, len(sym_list))}/{len(sym_list)} NSE stocks...",
        )

    if not candidates:
        progress.empty()
        return pd.DataFrame()

    progress.progress(1.0, text=f"Checking Market Cap for {len(candidates)} matched stocks...")
    mcap_map = fetch_market_caps_parallel([c["Symbol"] for c in candidates])
    progress.empty()

    final_rows: List[Dict] = []
    for c in candidates:
        mcap = mcap_map.get(c["Symbol"])
        if mcap is not None and mcap < min_mcap_cr:
            continue
        c["MCap"] = round(mcap, 0) if mcap is not None else None
        final_rows.append(c)

    if not final_rows:
        return pd.DataFrame()

    result = pd.DataFrame(final_rows)
    return result.sort_values(
        by=["Touch Date", "Distance", "MCap"],
        ascending=[False, True, False],
        na_position="last",
    ).reset_index(drop=True)


def render_card(row: Dict) -> None:
    status = row["Status"]
    if status == "TOUCHING OB":
        bg, fg = "#DCFCE7", "#166534"
    elif status == "APPROACHING OB":
        bg, fg = "#FEF3C7", "#92400E"
    elif status == "RECENT OB TOUCH":
        bg, fg = "#EDE9FE", "#5B21B6"
    else:
        bg, fg = "#F3F4F6", "#374151"

    mcap_val = row.get("MCap")
    mcap_text = f"₹{int(mcap_val):,} Cr" if mcap_val is not None and pd.notna(mcap_val) else "N/A"
    dist_val = row["Distance"]
    dist_text = "Inside OB" if dist_val == 0 else f"{dist_val:+.2f}%"

    st.markdown(
        f"""
        <div style="background:#fff;border:1px solid #e5e7eb;border-radius:14px;padding:14px 16px;margin-bottom:12px;box-shadow:0 1px 3px rgba(0,0,0,0.06);">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <span style="font-size:20px;font-weight:800;color:#1d4ed8;">{row['Symbol']}</span>
            <span style="font-size:19px;font-weight:700;color:#111827;">₹{row['LTP']:.2f}</span>
          </div>
          <div style="margin-top:8px;display:flex;flex-wrap:wrap;gap:8px;align-items:center;">
            <span style="background:#eff6ff;color:#1e40af;padding:4px 10px;border-radius:8px;font-size:13px;font-weight:600;">
              OB: ₹{row['OB Low']} – ₹{row['OB High']}
            </span>
            <span style="background:{bg};color:{fg};padding:4px 9px;border-radius:8px;font-size:12px;font-weight:700;">
              {status}
            </span>
            <span style="background:#f3f4f6;color:#374151;padding:4px 9px;border-radius:8px;font-size:12px;font-weight:600;">
              RSI: {row['RSI']:.1f}
            </span>
          </div>
          <div style="margin-top:8px;display:flex;justify-content:space-between;font-size:12px;color:#6b7280;">
            <span>{dist_text} • MCap: {mcap_text}</span>
            <span><strong style="color:#111827;">{row['Touch Date']}</strong></span>
          </div>
          <div style="margin-top:10px;">
            <a href="{row['TradingView']}" target="_blank" style="display:block;text-align:center;background:#111827;color:#fff;text-decoration:none;font-weight:700;font-size:14px;padding:9px 12px;border-radius:10px;">
              TV — Open TradingView Chart ↗
            </a>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


st.set_page_config(page_title="Daily Bullish OB Scanner (All NSE)", page_icon="📈", layout="wide")
st.title("📈 Daily Bullish OB Scanner (All NSE)")

with st.sidebar:
    st.header("Stock Universe")
    universe_name = st.selectbox("Select NSE List", list(NSE_URLS.keys()), index=0)
    custom_text = st.text_area("Extra NSE symbols (comma-separated)", placeholder="e.g. SHRINGARMS, KARAMTARA, FERMENTA")

    st.divider()
    st.header("Filters")
    min_mcap_cr = st.number_input("Min Market Cap (₹ Cr)", value=1000, min_value=0, step=100)
    above_200ema = st.checkbox("Above 200 EMA", value=False)
    use_rsi = st.checkbox("Use RSI Filter", value=False)
    rsi_min, rsi_max = st.slider("Daily RSI (14) Range", 10.0, 90.0, (20.0, 60.0), step=1.0)
    proximity_pct = st.slider("Early Alert Buffer (% above OB)", 0.5, 8.0, 3.0, step=0.5)
    pivot_len = st.slider("Pivot Strength (Swing Bars)", 2, 8, 3, step=1)
    lookback_days = st.slider("OB Lookback (Days)", 60, 220, 180, step=20)
    recent_touch_days = st.slider("Show Touches Within Last N Days", 1, 10, 5, step=1)

symbols, source_mode = load_nse_universe(NSE_URLS[universe_name])
if custom_text.strip():
    extra = [s.strip().upper().replace(".NS", "") for s in custom_text.split(",") if s.strip()]
    symbols = sorted(set(symbols + extra))

if source_mode == "fallback":
    st.warning(
        f"NSE live CSV temporarily blocked—scanning built-in {len(symbols)} stocks "
        "(includes SHRINGARMS, KARAMTARA, FERMENTA)."
    )

col_s1, col_s2 = st.columns([3, 1])
with col_s1:
    search_query = st.text_input("🔍 Search symbol (or type any NSE stock for instant live OB check)", placeholder="e.g. SHRINGARMS, KARAMTARA, FERMENTA")
with col_s2:
    st.write("")
    st.write("")
    instant_check = st.button("⚡ Live Check", use_container_width=True)

if instant_check and search_query.strip():
    with st.spinner(f"Checking {search_query.strip().upper()} live..."):
        live_res = check_live_symbol(
            search_query,
            pivot_len=pivot_len,
            lookback_days=lookback_days,
            proximity_pct=proximity_pct,
            recent_touch_days=recent_touch_days,
        )
    if live_res:
        render_card(live_res)
    else:
        st.warning(f"{search_query.strip().upper()} ka koi valid Daily Bullish OB nahi mila ya symbol galat hai.")

col_b1, col_b2 = st.columns([1, 4])
with col_b1:
    if st.button("🔄 Refresh Scan", type="primary", use_container_width=True):
        run_full_scan.clear()
with col_b2:
    st.caption(
        f"Scanning **{len(symbols)}** NSE stocks • **MCap ≥ ₹{min_mcap_cr:,} Cr** • "
        f"**RSI Filter:** {'ON' if use_rsi else 'OFF'} • **Above 200 EMA:** {'ON' if above_200ema else 'OFF'}"
    )

result_df = run_full_scan(
    symbols=tuple(symbols),
    min_mcap_cr=float(min_mcap_cr),
    above_200ema=above_200ema,
    use_rsi=use_rsi,
    rsi_min=float(rsi_min),
    rsi_max=float(rsi_max),
    proximity_pct=float(proximity_pct),
    pivot_len=int(pivot_len),
    lookback_days=int(lookback_days),
    recent_touch_days=int(recent_touch_days),
)

if search_query.strip() and not result_df.empty:
    filtered = result_df[result_df["Symbol"].str.contains(search_query.strip().upper(), na=False)]
else:
    filtered = result_df

st.caption(f"Last updated: **{dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}** • Matches: **{len(filtered)}**")

if filtered.empty:
    st.info("Abhi list mein koi match nahi hai. Upar symbol likhkar **⚡ Live Check** dabayein ya sidebar mein Buffer (%) badhayein.")
else:
    for _, r in filtered.iterrows():
        render_card(r.to_dict())
