"""Free external market data ingestion & caching (Yahoo Finance OHLCV+Volume, Splits, Macro, Q4 2026 live bars).

Fetches and caches locally under dz-engine/data/cache/external_yf/:
  - Daily OHLCV + AdjClose + Volume + Splits for all 503 NSE stocks (2015-present)
  - 8 Macro / Volatility / FX / Commodity series (INDIAVIX, NSEI, NSEBANK, INR=X, BZ=F, GSPC, USVIX, TNX)
  - Q4 2026 live 15m/60m bars stitched cleanly onto immutable Kite Parquet into parquet_frames/extended_2026q4/
"""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from data import DEFAULT_FRAMES_DIR, PARQUET_DIR, load_raw_frame, load_universe

ROOT = Path(__file__).resolve().parent.parent
EXT_DIR = ROOT / "data" / "cache" / "external_yf"
EXT_DAILY_DIR = EXT_DIR / "daily_ohlcv"
EXT_MACRO_DIR = EXT_DIR / "macro"
EXT_LIVE_DIR = EXT_DIR / "live_q4_2026"
EXTENDED_FRAMES_DIR = PARQUET_DIR / "extended_2026q4"
SPLITS_YF_PATH = EXT_DIR / "splits_yf.json"

MACRO_SYMBOLS: Dict[str, str] = {
    "INDIAVIX": "^INDIAVIX",
    "NSEI": "^NSEI",
    "NSEBANK": "^NSEBANK",
    "USDINR": "INR=X",
    "BRENT": "BZ=F",
    "SPX": "^GSPC",
    "USVIX": "^VIX",
    "US10Y": "^TNX",
}

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json",
}
_THREAD_LOCAL = threading.local()
_RATE_LOCK = threading.Lock()


def _get_session() -> requests.Session:
    if not hasattr(_THREAD_LOCAL, "session"):
        s = requests.Session()
        s.headers.update(_HEADERS)
        _THREAD_LOCAL.session = s
    return _THREAD_LOCAL.session


def fetch_yahoo_chart(
    symbol: str,
    interval: str = "1d",
    period1: int = 1420070400,
    period2: int = 1850000000,
    range_str: Optional[str] = None,
    events: str = "",
    max_retries: int = 4,
) -> Optional[dict]:
    """Fetch Yahoo Finance v8 chart JSON with retries and exponential backoff."""
    from urllib.parse import quote

    enc = quote(symbol, safe="")
    if range_str:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{enc}?range={range_str}&interval={interval}"
    else:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{enc}?period1={period1}&period2={period2}&interval={interval}"
    if events:
        url += f"&events={events}"

    sess = _get_session()
    for attempt in range(max_retries):
        try:
            r = sess.get(url, timeout=15)
            if r.status_code == 200:
                payload = r.json()
                res = (payload.get("chart") or {}).get("result")
                if res and isinstance(res, list) and res[0].get("timestamp"):
                    return res[0]
                return None
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(0.5 * (2 ** attempt))
                continue
            return None
        except requests.RequestException:
            time.sleep(0.4 * (2 ** attempt))
    return None


def _parse_chart_to_df(res: dict, intraday: bool = False) -> pd.DataFrame:
    ts_raw = res.get("timestamp") or []
    if not ts_raw:
        return pd.DataFrame()
    q = (res.get("indicators") or {}).get("quote", [{}])[0]
    adj_list = (res.get("indicators") or {}).get("adjclose", [{}])
    adj_close = adj_list[0].get("adjclose") if adj_list else None

    ts = pd.to_datetime(ts_raw, unit="s", utc=True).tz_convert("Asia/Kolkata")
    if intraday:
        ts = ts.tz_localize(None)
    else:
        ts = ts.normalize().tz_localize(None)

    data = {
        "timestamp": ts,
        "open": q.get("open"),
        "high": q.get("high"),
        "low": q.get("low"),
        "close": q.get("close"),
        "volume": q.get("volume"),
    }
    if not intraday and adj_close is not None:
        data["adjclose"] = adj_close
    df = pd.DataFrame(data)
    for col in ["open", "high", "low", "close", "volume"] + (["adjclose"] if "adjclose" in df.columns else []):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"]).copy()
    if intraday:
        # Restrict strictly to NSE continuous market hours 09:15..15:30 IST
        hm = df["timestamp"].dt.hour * 60 + df["timestamp"].dt.minute
        df = df[(hm >= 9 * 60 + 15) & (hm <= 15 * 60 + 30)].copy()
        df["timestamp"] = df["timestamp"].dt.floor("min")
    df["volume"] = df["volume"].fillna(0.0).clip(lower=0.0)
    df = df.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
    return df


def fetch_macro_series(force: bool = False) -> Dict[str, pd.DataFrame]:
    """Download and cache all 8 macro/volatility/FX/commodity daily series."""
    EXT_MACRO_DIR.mkdir(parents=True, exist_ok=True)
    out: Dict[str, pd.DataFrame] = {}
    for name, sym in MACRO_SYMBOLS.items():
        pq = EXT_MACRO_DIR / f"{name}__1d.parquet"
        if pq.exists() and not force:
            df = pd.read_parquet(pq)
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            out[name] = df
            continue
        res = fetch_yahoo_chart(sym, interval="1d")
        if res is None:
            continue
        df = _parse_chart_to_df(res, intraday=False)
        if not df.empty:
            df.to_parquet(pq, index=False, compression="snappy")
            out[name] = df
    return out


def load_macro_series(name: str) -> pd.DataFrame:
    pq = EXT_MACRO_DIR / f"{name}__1d.parquet"
    if not pq.exists():
        return pd.DataFrame()
    df = pd.read_parquet(pq)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def load_all_macro() -> Dict[str, pd.DataFrame]:
    return {name: load_macro_series(name) for name in MACRO_SYMBOLS if (EXT_MACRO_DIR / f"{name}__1d.parquet").exists()}


def _fetch_one_stock_daily(ticker: str, force: bool = False) -> Tuple[str, bool, dict]:
    pq = EXT_DAILY_DIR / f"{ticker}__1d_yf.parquet"
    splits_meta: dict = {}
    if pq.exists() and not force:
        return ticker, True, splits_meta
    res = fetch_yahoo_chart(ticker, interval="1d", events="splits")
    if res is None:
        return ticker, False, splits_meta
    df = _parse_chart_to_df(res, intraday=False)
    if df.empty:
        return ticker, False, splits_meta
    df.to_parquet(pq, index=False, compression="snappy")
    ev_splits = (res.get("events") or {}).get("splits") or {}
    if ev_splits:
        splits_meta = {
            pd.to_datetime(int(k), unit="s", utc=True).tz_convert("Asia/Kolkata").strftime("%Y-%m-%d"): float(v.get("numerator", 1.0)) / max(1e-9, float(v.get("denominator", 1.0)))
            for k, v in ev_splits.items()
            if isinstance(v, dict)
        }
    return ticker, True, splits_meta


def fetch_universe_daily_yf(
    tickers: Optional[List[str]] = None,
    max_workers: int = 8,
    force: bool = False,
) -> Tuple[int, int]:
    """Download Yahoo Finance daily OHLCV + AdjClose + Volume + Splits for universe tickers."""
    EXT_DAILY_DIR.mkdir(parents=True, exist_ok=True)
    tickers = tickers or load_universe()
    existing_splits = json.loads(SPLITS_YF_PATH.read_text()) if SPLITS_YF_PATH.exists() else {}

    ok_count = 0
    fail_count = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_fetch_one_stock_daily, t, force): t for t in tickers}
        for fut in as_completed(futs):
            t, ok, sp = fut.result()
            if ok:
                ok_count += 1
                if sp:
                    existing_splits[t] = sp
            else:
                fail_count += 1

    SPLITS_YF_PATH.write_text(json.dumps(existing_splits, indent=2, sort_keys=True), encoding="utf-8")
    return ok_count, fail_count


def _fetch_one_stock_live(ticker: str, force: bool = False) -> Tuple[str, bool]:
    ok_all = True
    for iv in ("15m", "60m"):
        pq = EXT_LIVE_DIR / f"{ticker}__{iv}.parquet"
        if pq.exists() and not force:
            continue
        res = fetch_yahoo_chart(ticker, interval=iv, range_str="60d")
        if res is None:
            ok_all = False
            continue
        df = _parse_chart_to_df(res, intraday=True)
        if df.empty:
            ok_all = False
            continue
        df.to_parquet(pq, index=False, compression="snappy")
    return ticker, ok_all


def fetch_universe_live_q4_2026(
    tickers: Optional[List[str]] = None,
    max_workers: int = 8,
    force: bool = False,
) -> Tuple[int, int]:
    """Download recent 60d 15m & 60m bars from Yahoo Finance for unseen Q4 2026 window."""
    EXT_LIVE_DIR.mkdir(parents=True, exist_ok=True)
    tickers = tickers or load_universe()
    ok_count = 0
    fail_count = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_fetch_one_stock_live, t, force): t for t in tickers}
        for fut in as_completed(futs):
            _, ok = fut.result()
            if ok:
                ok_count += 1
            else:
                fail_count += 1
    return ok_count, fail_count


def load_yf_daily(ticker: str) -> pd.DataFrame:
    pq = EXT_DAILY_DIR / f"{ticker}__1d_yf.parquet"
    if not pq.exists():
        return pd.DataFrame()
    df = pd.read_parquet(pq)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def build_extended_2026q4_frames(
    tickers: Optional[List[str]] = None,
    base_frames_dir: Path = DEFAULT_FRAMES_DIR,
    out_frames_dir: Path = EXTENDED_FRAMES_DIR,
    force: bool = False,
) -> dict:
    """Stitch immutable Kite Parquet (<=2026-10-01) + Yahoo post-Kite bars (>2026-10-01) cleanly.

    Keeps historical Kite bars bit-identical up to 2026-10-01, only appending new post-cutoff bars
    when price continuity matches cleanly (checks overlap median ratio within 5% to reject split/unadjusted mismatch).
    """
    out_frames_dir.mkdir(parents=True, exist_ok=True)
    tickers = tickers or load_universe()
    cols = ["timestamp", "open", "high", "low", "close"]
    stats = {"1d_extended": 0, "60m_extended": 0, "15m_extended": 0, "skipped_ratio": 0}

    cutoff_day = pd.Timestamp("2026-10-01")
    cutoff_ts = pd.Timestamp("2026-10-01 15:30:00")

    for t in tickers:
        # 1d
        out_1d = out_frames_dir / f"{t}__1d.parquet"
        if force or not out_1d.exists():
            k1d = load_raw_frame(t, "1d", frames_dir=base_frames_dir)
            y1d = load_yf_daily(t)
            if not k1d.empty and not y1d.empty:
                k_last_dt = pd.to_datetime(k1d["timestamp"]).max()
                k_tail = k1d[k1d["timestamp"] >= (k_last_dt - pd.Timedelta(days=14))]
                ov = pd.merge(k_tail[["timestamp", "close"]], y1d[["timestamp", "close"]], on="timestamp", suffixes=("_k", "_y"))
                ratio_ok = len(ov) >= 3 and abs((ov["close_y"] / ov["close_k"]).median() - 1.0) < 0.05
                if ratio_ok:
                    add = y1d[y1d["timestamp"] > k_last_dt][cols].copy()
                    comb = pd.concat([k1d[cols], add], ignore_index=True)
                    comb = comb.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
                    comb.to_parquet(out_1d, index=False, compression="snappy")
                    stats["1d_extended"] += 1
                else:
                    k1d[cols].to_parquet(out_1d, index=False, compression="snappy")
                    stats["skipped_ratio"] += 1
            elif not k1d.empty:
                k1d[cols].to_parquet(out_1d, index=False, compression="snappy")

        # 60m & 15m
        for iv in ("60m", "15m"):
            out_iv = out_frames_dir / f"{t}__{iv}.parquet"
            if not force and out_iv.exists():
                continue
            kdf = load_raw_frame(t, iv, frames_dir=base_frames_dir)
            ypq = EXT_LIVE_DIR / f"{t}__{iv}.parquet"
            ydf = pd.read_parquet(ypq) if ypq.exists() else pd.DataFrame()
            if not ydf.empty:
                ydf["timestamp"] = pd.to_datetime(ydf["timestamp"])
                # Align Yahoo 60m bars to Kite :15 schedule if needed (Yahoo NSE 60m timestamps are 09:15, 10:15..15:15 IST)
                if iv == "60m":
                    mins = ydf["timestamp"].dt.minute
                    # Some YF endpoints emit :15, others :00; filter regular hours and snap :00 -> previous :15 only if off-grid
                    if (mins == 0).mean() > 0.5:
                        ydf["timestamp"] = ydf["timestamp"] + pd.Timedelta(minutes=15)
            if not kdf.empty and not ydf.empty:
                k_last = pd.to_datetime(kdf["timestamp"]).max()
                k_tail = kdf[kdf["timestamp"] >= cutoff_day - pd.Timedelta(days=25)]
                ov = pd.merge(
                    k_tail.assign(_d=pd.to_datetime(k_tail["timestamp"]).dt.normalize())[["_d", "close"]].groupby("_d").last(),
                    ydf.assign(_d=pd.to_datetime(ydf["timestamp"]).dt.normalize())[["_d", "close"]].groupby("_d").last(),
                    left_index=True, right_index=True, suffixes=("_k", "_y"),
                )
                ratio_ok = len(ov) >= 2 and abs((ov["close_y"] / ov["close_k"]).median() - 1.0) < 0.05
                if ratio_ok:
                    add = ydf[ydf["timestamp"] > max(cutoff_ts, k_last)][cols].copy()
                    comb = pd.concat([kdf[cols], add], ignore_index=True)
                    comb = comb.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
                    comb.to_parquet(out_iv, index=False, compression="snappy")
                    stats[f"{iv}_extended"] += 1
                else:
                    kdf[cols].to_parquet(out_iv, index=False, compression="snappy")
            elif not kdf.empty:
                kdf[cols].to_parquet(out_iv, index=False, compression="snappy")

    return stats
