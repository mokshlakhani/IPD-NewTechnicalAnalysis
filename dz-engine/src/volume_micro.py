"""Iteration 6 Volume Microstructure Estimators (Zero-Lookahead).

Implements:
1. Amihud (2002) illiquidity: E[|r_t| / (P_t * V_t)] over 20 trading days.
2. Gervais, Kaniel & Mingelgrin (2001) High-Volume Return Premium:
   relative volume RVOL_20 = V_t / median_{20}(V).
3. Blume, Easley & O'Hara (1994) Volume Precision + Our Original Twist (`vol_conviction`):
   compares base institutional absorption dry-up vs legout volume surge strictly up to leg_end.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from data import load_universe
from external_data import EXT_DAILY_DIR, EXT_DIR, load_yf_daily

VOL_PANEL_PATH = EXT_DIR / "_volume_panel.parquet"


def compute_amihud_20d(close: np.ndarray, volume: np.ndarray, window: int = 20) -> np.ndarray:
    """Log-scaled 20d Amihud (2002) illiquidity log10(1 + 1e9 * mean(|ret| / dollar_vol))."""
    c = np.asarray(close, dtype=float)
    v = np.asarray(volume, dtype=float)
    n = len(c)
    out = np.full(n, np.nan, dtype=float)
    if n < 2:
        return out
    ret = np.abs(pd.Series(c).pct_change().fillna(0.0).to_numpy(dtype=float))
    # Mask >35% single-day corporate-action split jumps
    ret = np.where(ret > 0.35, 0.0, ret)
    dv = np.where((c > 0) & (v > 0), c * v, np.nan)
    ratio = ret / dv
    mean_illiq = pd.Series(ratio).rolling(window, min_periods=max(5, window // 3)).mean().to_numpy(dtype=float)
    valid = np.isfinite(mean_illiq) & (mean_illiq >= 0)
    out[valid] = np.log10(1.0 + 1e9 * mean_illiq[valid])
    return out


def compute_rvol_20d(volume: np.ndarray, window: int = 20) -> np.ndarray:
    """Gervais, Kaniel & Mingelgrin (2001) relative volume vs trailing 20d median."""
    v = np.asarray(volume, dtype=float)
    vs = pd.Series(np.where(v > 0, v, np.nan))
    med = vs.rolling(window, min_periods=max(5, window // 3)).median()
    # Compare current bar to trailing window INCLUDING prior bars (shift(1) baseline avoids self-dilation)
    med_prev = med.shift(1)
    rvol = (vs / med_prev.replace(0.0, np.nan)).fillna(1.0).clip(0.1, 10.0)
    return rvol.to_numpy(dtype=float)


def compute_zone_volume_conviction(
    daily_dates: np.ndarray,
    daily_vol: np.ndarray,
    daily_rvol: np.ndarray,
    base_start_ts: pd.Timestamp,
    base_end_ts: pd.Timestamp,
    leg_start_ts: pd.Timestamp,
    leg_end_ts: pd.Timestamp,
    entry_day: pd.Timestamp,
) -> Tuple[float, float, float]:
    """Compute strictly pre-entry (date < entry_day) zone volume conviction metrics.

    Returns (base_vol_dryup, legout_rvol, vol_conviction):
      - base_vol_dryup: mean daily RVOL inside base / 1.0 (lower = quieter absorption)
      - legout_rvol: max daily RVOL during legout bars strictly before entry_day
      - vol_conviction: log(max(0.25, legout_rvol) / max(0.25, base_vol_dryup))
    Falls back cleanly to t-1 daily RVOL if intraday leg occurs on entry_day itself.
    """
    if len(daily_dates) == 0:
        return 1.0, 1.0, 0.0

    ed_np = np.datetime64(pd.Timestamp(entry_day).normalize())
    b0 = np.datetime64(pd.Timestamp(base_start_ts).normalize())
    b1 = np.datetime64(pd.Timestamp(base_end_ts).normalize())
    l0 = np.datetime64(pd.Timestamp(leg_start_ts).normalize())
    l1 = np.datetime64(pd.Timestamp(leg_end_ts).normalize())

    # Strictly t-1 cutoff: no volume bar on or after entry_day may be read!
    strict_end = int(np.searchsorted(daily_dates, ed_np, side="left"))
    if strict_end <= 0:
        return 1.0, 1.0, 0.0

    ds = daily_dates[:strict_end]
    rvs = daily_rvol[:strict_end]

    b_s = int(np.searchsorted(ds, b0, side="left"))
    b_e = int(np.searchsorted(ds, b1, side="right"))
    base_dry = float(np.nanmedian(rvs[b_s:b_e])) if b_e > b_s else float(rvs[strict_end - 1])

    l_s = int(np.searchsorted(ds, l0, side="left"))
    l_e = int(np.searchsorted(ds, l1, side="right"))
    leg_rv = float(np.nanmax(rvs[l_s:l_e])) if l_e > l_s else float(rvs[strict_end - 1])

    if not np.isfinite(base_dry) or base_dry <= 0:
        base_dry = 1.0
    if not np.isfinite(leg_rv) or leg_rv <= 0:
        leg_rv = 1.0
    conv = math.log(max(0.25, leg_rv) / max(0.25, base_dry))
    return float(np.clip(base_dry, 0.1, 5.0)), float(np.clip(leg_rv, 0.1, 8.0)), float(np.clip(conv, -2.5, 3.0))


def build_volume_panels(tickers: Optional[List[str]] = None, force: bool = False) -> Dict[str, dict]:
    """Build per-ticker numpy arrays {dates, vol, rvol20, amihud20} from Yahoo daily OHLCV."""
    tickers = tickers or load_universe()
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    if not force and VOL_PANEL_PATH.exists():
        df = pd.read_parquet(VOL_PANEL_PATH)
        df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.normalize()
        panels: Dict[str, dict] = {}
        for t, g in df.groupby("ticker", sort=False):
            g = g.sort_values("timestamp")
            panels[str(t)] = {
                "dates": g["timestamp"].to_numpy(dtype="datetime64[ns]"),
                "vol": g["volume"].to_numpy(dtype=float),
                "rvol20": g["rvol20"].to_numpy(dtype=float),
                "amihud20": g["amihud20"].to_numpy(dtype=float),
            }
        return panels

    chunks = []
    panels = {}
    for t in tickers:
        ydf = load_yf_daily(t)
        if ydf.empty or len(ydf) < 25:
            continue
        ts = pd.to_datetime(ydf["timestamp"]).dt.normalize()
        c = ydf["close"].to_numpy(dtype=float)
        v = ydf["volume"].to_numpy(dtype=float)
        rv = compute_rvol_20d(v, window=20)
        am = compute_amihud_20d(c, v, window=20)
        panels[t] = {
            "dates": ts.to_numpy(dtype="datetime64[ns]"),
            "vol": v,
            "rvol20": rv,
            "amihud20": am,
        }
        chunks.append(pd.DataFrame({
            "ticker": t,
            "timestamp": ts,
            "volume": v.astype(np.float32),
            "rvol20": rv.astype(np.float32),
            "amihud20": am.astype(np.float32),
        }))

    if chunks:
        full = pd.concat(chunks, ignore_index=True)
        full.to_parquet(VOL_PANEL_PATH, index=False, compression="snappy")
    return panels


def lookup_lagged_volume(panels: Optional[Dict[str, dict]], ticker: str, entry_day: pd.Timestamp) -> Tuple[float, float]:
    """Strictly t-1 lookup returning (rvol_20d, amihud_illiq_20d)."""
    if not panels or ticker not in panels:
        return 1.0, 0.5
    p = panels[ticker]
    ds = p["dates"]
    pos = int(np.searchsorted(ds, np.datetime64(pd.Timestamp(entry_day).normalize()), side="left")) - 1
    if pos < 0:
        return 1.0, 0.5
    rv = float(p["rvol20"][pos])
    am = float(p["amihud20"][pos])
    return (rv if np.isfinite(rv) else 1.0), (am if np.isfinite(am) else 0.5)
