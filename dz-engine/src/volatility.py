"""Drift-independent volatility, time-series regime, and microstructure dispersion estimators.

Implements:
1. Fast vectorized Wilder ATR.
2. Yang & Zhang (2000) drift-independent, gap-aware OHLC volatility estimator +
   our custom Coil-to-Impulse ratio & pre-breakout Impulse Z-score.
3. Lo & MacKinlay (1988) rolling Variance Ratio VR(q) and Kaufman Path Efficiency
   to separate persistent trends from mean-reverting chop.
4. Moreira & Muir (2017) lagged volatility scaling and Moskowitz, Ooi & Pedersen (2012)
   multi-horizon time-series momentum (TSMOM) market/sector signals.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd


from fast_kernels import wilder_atr_jit


def wilder_atr_arrays(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    """Numba-JIT Wilder-smoothed ATR matching legacy wilder_atr exactly."""
    return wilder_atr_jit(
        np.asarray(high, dtype=np.float64),
        np.asarray(low, dtype=np.float64),
        np.asarray(close, dtype=np.float64),
        int(period),
    )


def wilder_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """DataFrame wrapper returning a Series aligned to df.index."""
    arr = wilder_atr_arrays(
        df["high"].to_numpy(dtype=float),
        df["low"].to_numpy(dtype=float),
        df["close"].to_numpy(dtype=float),
        period=period,
    )
    return pd.Series(arr, index=df.index, dtype=float)


def yang_zhang_vol(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    window: int = 14,
    annualize: bool = False,
    bars_per_year: float = 252.0,
) -> np.ndarray:
    """Yang & Zhang (2000) minimum-variance, drift-independent OHLC volatility estimator.

    Returns per-bar log-return standard deviation (or annualized if annualize=True).
    First `window` entries are NaN because overnight returns require prev_close.
    """
    n = len(close)
    out = np.full(n, np.nan, dtype=float)
    if n <= window or window < 2:
        return out

    o = np.asarray(open_, dtype=float)
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)

    prev_c = np.empty(n, dtype=float)
    prev_c[0] = np.nan
    prev_c[1:] = c[:-1]

    safe = (o > 0) & (h > 0) & (l > 0) & (c > 0) & (prev_c > 0)
    overnight = np.full(n, np.nan, dtype=float)
    intraday = np.full(n, np.nan, dtype=float)
    rs = np.full(n, np.nan, dtype=float)

    overnight[safe] = np.log(o[safe] / prev_c[safe])
    intraday[safe] = np.log(c[safe] / o[safe])
    u = np.zeros(n, dtype=float)
    d = np.zeros(n, dtype=float)
    u[safe] = np.log(h[safe] / o[safe])
    d[safe] = np.log(l[safe] / o[safe])
    rs[safe] = np.maximum(0.0, u[safe] * (u[safe] - intraday[safe]) + d[safe] * (d[safe] - intraday[safe]))

    k = 0.34 / (1.34 + (window + 1.0) / (window - 1.0))

    s_o = pd.Series(overnight).rolling(window, min_periods=window).var(ddof=1).to_numpy()
    s_c = pd.Series(intraday).rolling(window, min_periods=window).var(ddof=1).to_numpy()
    s_rs = pd.Series(rs).rolling(window, min_periods=window).mean().to_numpy()

    var_yz = np.maximum(0.0, s_o + k * s_c + (1.0 - k) * s_rs)
    vol = np.sqrt(var_yz)
    if annualize:
        vol = vol * np.sqrt(bars_per_year)
    return vol


def rogers_satchell_bar(open_: np.ndarray, high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    """Single-bar Rogers-Satchell variance term u(u-c) + d(d-c)."""
    o = np.asarray(open_, dtype=float)
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    safe = (o > 0) & (h > 0) & (l > 0) & (c > 0)
    rs = np.zeros(len(c), dtype=float)
    u = np.log(h[safe] / o[safe])
    d = np.log(l[safe] / o[safe])
    cc = np.log(c[safe] / o[safe])
    rs[safe] = np.maximum(0.0, u * (u - cc) + d * (d - cc))
    return rs


def yz_coil_impulse_features(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    yz_vol: np.ndarray,
    rs_bar: np.ndarray,
    base_start: int,
    base_end: int,
    leg_start: int,
    leg_end: int,
) -> Tuple[float, float]:
    """Our Twist #1: pre-breakout Yang-Zhang Coil-to-Impulse metrics.

    Strictly uses volatility at leg_start - 1 (before breakout bar) to avoid self-dampening.
    Returns (yz_coil_ratio, yz_impulse_z):
      - yz_coil_ratio: sqrt(mean RS variance across base) / sigma_pre (lower = tighter coil).
      - yz_impulse_z: |ln(C_leg_end / O_leg_start)| / (sigma_pre * sqrt(leg_len)) (higher = cleaner thrust).
    """
    ref_idx = max(0, leg_start - 1)
    sigma_pre = yz_vol[ref_idx] if ref_idx < len(yz_vol) else np.nan
    if not np.isfinite(sigma_pre) or sigma_pre <= 1e-8:
        # fallback to earliest finite value up to leg_start
        sigma_pre = yz_vol[leg_start] if leg_start < len(yz_vol) else np.nan
    if not np.isfinite(sigma_pre) or sigma_pre <= 1e-8:
        return np.nan, np.nan

    base_rs_mean = float(np.mean(rs_bar[base_start:base_end + 1]))
    yz_coil_ratio = float(np.sqrt(max(0.0, base_rs_mean)) / sigma_pre)

    leg_len = max(1, leg_end - leg_start + 1)
    o0 = o[leg_start]
    c1 = c[leg_end]
    if o0 <= 0 or c1 <= 0:
        return yz_coil_ratio, np.nan
    leg_log_move = abs(float(np.log(c1 / o0)))
    yz_impulse_z = float(leg_log_move / (sigma_pre * np.sqrt(leg_len)))
    return yz_coil_ratio, yz_impulse_z


def variance_ratio_series(close: np.ndarray, q: int = 4, window: int = 32) -> np.ndarray:
    """Lo & MacKinlay (1988) rolling Variance Ratio VR(q) on log closes.

    VR(q) > 1 indicates positive serial correlation (persistent trend);
    VR(q) < 1 indicates negative serial correlation (mean-reverting chop).
    """
    c = np.asarray(close, dtype=float)
    n = len(c)
    vr = np.full(n, np.nan, dtype=float)
    if n < window + q + 1:
        return vr
    safe_c = np.where(c > 0, c, 1.0)
    log_c = np.where(c > 0, np.log(safe_c), np.nan)
    r1 = pd.Series(np.diff(log_c, prepend=np.nan))
    rq = pd.Series(log_c - np.roll(log_c, q))
    rq.iloc[:q] = np.nan

    var1 = r1.rolling(window, min_periods=window).var(ddof=1)
    varq = rq.rolling(window, min_periods=window).var(ddof=1)
    denom = q * var1
    valid = (denom > 1e-14) & np.isfinite(varq) & np.isfinite(denom)
    vr_s = np.full(n, np.nan, dtype=float)
    vr_s[valid.to_numpy()] = (varq[valid] / denom[valid]).to_numpy()
    return vr_s


def efficiency_ratio_series(close: np.ndarray, window: int = 14) -> np.ndarray:
    """Kaufman directional Efficiency Ratio: |P_t - P_{t-w}| / sum(|P_i - P_{i-1}|)."""
    c = np.asarray(close, dtype=float)
    n = len(c)
    er = np.full(n, np.nan, dtype=float)
    if n <= window:
        return er
    s = pd.Series(c)
    net = (s - s.shift(window)).abs()
    path = s.diff().abs().rolling(window, min_periods=window).sum()
    valid = (path > 1e-12) & net.notna()
    er[valid.to_numpy()] = (net[valid] / path[valid]).to_numpy()
    return er


def build_index_regime_table(df_index: pd.DataFrame) -> pd.DataFrame:
    """Compute daily market/sector regime indicators indexed by normalized trading date.

    Callers MUST index strictly by `searchsorted(entry_day, side='left') - 1` so only
    bars strictly BEFORE the entry day (t-1 close) are visible.
    """
    if df_index.empty:
        return pd.DataFrame()
    d = df_index.copy()
    d["timestamp"] = pd.to_datetime(d["timestamp"]).dt.normalize()
    d = d.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)

    c = d["close"].to_numpy(dtype=float)
    o = d["open"].to_numpy(dtype=float)
    h = d["high"].to_numpy(dtype=float)
    l = d["low"].to_numpy(dtype=float)

    yz20 = yang_zhang_vol(o, h, l, c, window=20, annualize=True, bars_per_year=252.0)
    yz20_s = pd.Series(yz20)
    yz_med120 = yz20_s.rolling(120, min_periods=30).median().to_numpy()
    yz_vol_ratio = np.where((yz_med120 > 1e-6) & np.isfinite(yz20), yz20 / yz_med120, 1.0)

    cs = pd.Series(c)
    log_r1 = np.log(cs / cs.shift(1))
    vol20 = log_r1.rolling(20, min_periods=10).std().to_numpy() * np.sqrt(252.0)
    vol63 = log_r1.rolling(63, min_periods=20).std().to_numpy() * np.sqrt(252.0)

    ret21 = cs.pct_change(21).to_numpy()
    ret63 = cs.pct_change(63).to_numpy()
    # Moskowitz, Ooi & Pedersen (2012) volatility-normalized TSMOM signal
    ann_r21 = ret21 * (252.0 / 21.0)
    ann_r63 = ret63 * (252.0 / 63.0)
    z21 = np.where(vol20 > 1e-6, np.clip(ann_r21 / vol20, -2.5, 2.5), 0.0)
    z63 = np.where(vol63 > 1e-6, np.clip(ann_r63 / vol63, -2.5, 2.5), 0.0)
    tsmom = 0.5 * z63 + 0.5 * z21

    dma200 = cs.rolling(200, min_periods=100).mean().to_numpy()
    above200 = np.where(np.isfinite(dma200), (c > dma200).astype(float), np.nan)
    vr4 = variance_ratio_series(c, q=4, window=32)

    out = pd.DataFrame({
        "timestamp": d["timestamp"],
        "close": c,
        "yz_ann_20": yz20,
        "yz_vol_ratio": yz_vol_ratio,
        "ret21": ret21,
        "ret63": ret63,
        "tsmom": tsmom,
        "above200": above200,
        "vr4": vr4,
    }).set_index("timestamp")
    return out


def build_all_regime_tables(indices: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    return {name: build_index_regime_table(df) for name, df in indices.items() if not df.empty}
