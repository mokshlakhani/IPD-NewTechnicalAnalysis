"""NSE-500 Cross-Sectional Market Breadth, Daniel-Moskowitz (2016) Bear-Vol Crash,
Barroso-Santa-Clara (2015) 126d Realized Volatility, and Jegadeesh-Titman Stock RS.

All outputs are strictly indexed by trading date and queried via `searchsorted(day, side='left') - 1`
so only t-1 close data (strictly prior to entry day) is ever visible.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from data import DEFAULT_FRAMES_DIR, KITE_CACHE_DIR, PARQUET_DIR, load_index_daily, load_raw_frame, load_universe
from volatility import yang_zhang_vol


def _compute_breadth_and_rs(
    tickers: List[str],
    frames_dir: Path = DEFAULT_FRAMES_DIR,
    kite_cache_dir: Path = KITE_CACHE_DIR,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build market-wide breadth table and per-ticker 63d/21d excess-return matrices."""
    nf = load_index_daily("NIFTY50", kite_cache_dir=kite_cache_dir)
    if Path(frames_dir).name == "extended_2026q4":
        from external_data import load_macro_series
        ynf = load_macro_series("NSEI")
        if not ynf.empty:
            cols_i = ["timestamp", "open", "high", "low", "close"]
            nf["timestamp"] = pd.to_datetime(nf["timestamp"]).dt.normalize()
            ynf["timestamp"] = pd.to_datetime(ynf["timestamp"]).dt.normalize()
            k_max = nf["timestamp"].max()
            add = ynf[ynf["timestamp"] > k_max][cols_i]
            if not add.empty:
                nf = pd.concat([nf[cols_i], add], ignore_index=True)
    nf["timestamp"] = pd.to_datetime(nf["timestamp"]).dt.normalize()
    nf = nf.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)

    nf_c = nf["close"].to_numpy(dtype=float)
    nf_o = nf["open"].to_numpy(dtype=float)
    nf_h = nf["high"].to_numpy(dtype=float)
    nf_l = nf["low"].to_numpy(dtype=float)
    nf_s = pd.Series(nf_c, index=nf["timestamp"])
    nf_log_r = np.log(nf_s / nf_s.shift(1))

    # Barroso & Santa-Clara (2015): 126-day trailing annualized realized vol + ratio to long-run median
    barroso_vol_126 = nf_log_r.rolling(126, min_periods=40).std() * np.sqrt(252.0)
    barroso_med = barroso_vol_126.expanding(min_periods=40).median()
    barroso_vol_ratio = (barroso_vol_126 / barroso_med.replace(0.0, np.nan)).fillna(1.0)

    # Daniel & Moskowitz (2016) Bear-Vol Crash indicator
    yz20 = pd.Series(yang_zhang_vol(nf_o, nf_h, nf_l, nf_c, window=20, annualize=True), index=nf["timestamp"])
    yz_med120 = yz20.rolling(120, min_periods=30).median()
    yz_vol_ratio = (yz20 / yz_med120.replace(0.0, np.nan)).fillna(1.0)
    dd_252 = nf_s / nf_s.rolling(252, min_periods=60).max() - 1.0
    dm_crash_flag = ((dd_252 < -0.10) & (yz_vol_ratio > 1.20)).astype(float)

    nf_ret21 = nf_s.pct_change(21)
    nf_ret63 = nf_s.pct_change(63)

    # Collect aligned close matrix across all 503 NSE stocks
    close_cols: Dict[str, pd.Series] = {}
    for t in tickers:
        d = load_raw_frame(t, "1d", frames_dir=frames_dir)
        if d.empty or len(d) < 65:
            continue
        s = pd.Series(d["close"].to_numpy(dtype=float), index=pd.to_datetime(d["timestamp"]).dt.normalize())
        s = s[~s.index.duplicated(keep="last")]
        close_cols[t] = s

    close_mat = pd.DataFrame(close_cols).sort_index()
    # Clean extreme >35% single-day split jumps from breadth/return calculations
    ret1 = close_mat.pct_change(fill_method=None)
    clean_ret1 = ret1.where(ret1.abs() <= 0.35, 0.0)
    clean_px = (1.0 + clean_ret1.fillna(0.0)).cumprod()
    clean_px = clean_px.where(close_mat.notna())

    sma50 = clean_px.rolling(50, min_periods=35).mean()
    above50 = (clean_px > sma50).astype(float).where(sma50.notna())
    breadth_50dma = above50.mean(axis=1).astype(float).fillna(0.5)

    hi20 = clean_px.rolling(20, min_periods=15).max()
    lo20 = clean_px.rolling(20, min_periods=15).min()
    pct_hi20 = (clean_px >= hi20 - 1e-9).astype(float).where(hi20.notna()).mean(axis=1).astype(float).fillna(0.0)
    pct_lo20 = (clean_px <= lo20 + 1e-9).astype(float).where(lo20.notna()).mean(axis=1).astype(float).fillna(0.0)
    breadth_20d_hl = pct_hi20 - pct_lo20

    ret20 = clean_px.pct_change(20, fill_method=None)
    ret21 = clean_px.pct_change(21, fill_method=None)
    ret63 = clean_px.pct_change(63, fill_method=None)
    cs_dispersion_20d = ret20.std(axis=1).fillna(0.06)

    # Jegadeesh-Titman excess return vs NIFTY 50
    ex63 = ret63.sub(nf_ret63.reindex(close_mat.index), axis=0)
    ex21 = ret21.sub(nf_ret21.reindex(close_mat.index), axis=0)

    breadth_df = pd.DataFrame({
        "breadth_50dma": breadth_50dma,
        "breadth_20d_hl": breadth_20d_hl,
        "cs_dispersion_20d": cs_dispersion_20d,
        "barroso_vol_126": barroso_vol_126.reindex(close_mat.index).ffill(),
        "barroso_vol_ratio": barroso_vol_ratio.reindex(close_mat.index).ffill().fillna(1.0),
        "dm_crash_flag": dm_crash_flag.reindex(close_mat.index).ffill().fillna(0.0),
        "nifty_dd_252": dd_252.reindex(close_mat.index).ffill().fillna(0.0),
        "nifty_close": nf_s.reindex(close_mat.index).ffill(),
    })
    breadth_df.index.name = "timestamp"

    # Store compact excess return matrix with multi-level or stacked parquet
    ex63.index.name = "timestamp"
    ex21.index.name = "timestamp"
    rs_panel = pd.concat({"ex63": ex63, "ex21": ex21}, axis=1)
    return breadth_df, rs_panel


def load_or_build_breadth(
    tickers: Optional[List[str]] = None,
    frames_dir: Path = DEFAULT_FRAMES_DIR,
    parquet_dir: Path = PARQUET_DIR,
    force_rebuild: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load cached NSE-500 breadth & stock relative strength tables, or compute and cache once."""
    out_dir = Path(parquet_dir) / Path(frames_dir).name
    out_dir.mkdir(parents=True, exist_ok=True)
    b_path = out_dir / "_nse500_breadth.parquet"
    r_path = out_dir / "_stock_rs.parquet"
    if not force_rebuild and b_path.exists() and r_path.exists():
        b_df = pd.read_parquet(b_path)
        r_df = pd.read_parquet(r_path)
        b_df.index = pd.to_datetime(b_df.index)
        r_df.index = pd.to_datetime(r_df.index)
        return b_df, r_df

    tickers = tickers or load_universe()
    b_df, r_df = _compute_breadth_and_rs(tickers, frames_dir=frames_dir)
    b_df.to_parquet(b_path, compression="snappy")
    r_df.to_parquet(r_path, compression="snappy")
    return b_df, r_df


def lookup_lagged_breadth(breadth_df: Optional[pd.DataFrame], entry_day: pd.Timestamp) -> dict:
    """Strictly t-1 lookup of market breadth and Barroso/DM indicators prior to entry_day."""
    default = dict(
        breadth_50dma=0.5, breadth_20d_hl=0.0, cs_dispersion_20d=0.06,
        barroso_vol_126=0.15, barroso_vol_ratio=1.0, dm_crash_flag=0.0, nifty_dd_252=0.0,
    )
    if breadth_df is None or breadth_df.empty:
        return default
    pos = int(breadth_df.index.searchsorted(entry_day, side="left")) - 1
    if pos < 0:
        return default
    row = breadth_df.iloc[pos]
    return {k: (float(row[k]) if pd.notna(row[k]) else default[k]) for k in default}


def lookup_lagged_stock_rs(
    rs_ex63: Optional[pd.DataFrame],
    rs_ex21: Optional[pd.DataFrame],
    ticker: str,
    entry_day: pd.Timestamp,
) -> Tuple[float, float]:
    """Strictly t-1 lookup of ticker's 63d and 21d excess return vs NIFTY 50."""
    ex63_val, ex21_val = 0.0, 0.0
    if rs_ex63 is not None and ticker in rs_ex63.columns:
        pos = int(rs_ex63.index.searchsorted(entry_day, side="left")) - 1
        if pos >= 0:
            v = rs_ex63[ticker].iloc[pos]
            if pd.notna(v):
                ex63_val = float(v)
    if rs_ex21 is not None and ticker in rs_ex21.columns:
        pos = int(rs_ex21.index.searchsorted(entry_day, side="left")) - 1
        if pos >= 0:
            v = rs_ex21[ticker].iloc[pos]
            if pd.notna(v):
                ex21_val = float(v)
    return ex63_val, ex21_val
