"""Microstructure liquidity & range-compression estimators.

Implements:
1. Corwin & Schultz (2012), 'A Simple Way to Estimate Bid-Ask Spreads from Daily High
   and Low Prices', Journal of Finance 67(2), 719-760 — with overnight gap adjustment
   and 20-day rolling smoothing.
2. Garman & Klass (1980) OHLC range volatility estimator and base-to-pre-leg compression.
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import pandas as pd


_CS_DENOM = 3.0 - 2.0 * math.sqrt(2.0)


def corwin_schultz_spread(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    window: int = 20,
    overnight_adjust: bool = True,
) -> np.ndarray:
    """Corwin & Schultz (2012) high-low effective bid-ask spread proxy (per-day, floored at 0).

    Returns 20-day rolling smoothed proportional spread S_t (e.g. 0.002 = 20 bps).
    Spread at index t depends only on bars up to index t (callers lookup t-1).
    """
    h = np.asarray(high, dtype=float).copy()
    l = np.asarray(low, dtype=float).copy()
    c = np.asarray(close, dtype=float)
    n = len(c)
    s_raw = np.zeros(n, dtype=float)
    if n < 2:
        return s_raw

    h_adj = h.copy()
    l_adj = l.copy()
    if overnight_adjust:
        # Adjust day t+1 H/L for overnight jumps vs close_t (Corwin-Schultz Section I.C)
        for i in range(1, n):
            if l[i] > c[i - 1]:
                shift = l[i] - c[i - 1]
                h_adj[i] -= shift
                l_adj[i] -= shift
            elif h[i] < c[i - 1]:
                shift = c[i - 1] - h[i]
                h_adj[i] += shift
                l_adj[i] += shift

    valid = (h_adj > 0) & (l_adj > 0) & (h_adj >= l_adj)
    for t in range(1, n):
        if not (valid[t - 1] and valid[t]):
            continue
        r1 = math.log(h_adj[t - 1] / l_adj[t - 1])
        r2 = math.log(h_adj[t] / l_adj[t])
        beta = r1 * r1 + r2 * r2
        h2 = h_adj[t - 1] if h_adj[t - 1] >= h_adj[t] else h_adj[t]
        l2 = l_adj[t - 1] if l_adj[t - 1] <= l_adj[t] else l_adj[t]
        if l2 <= 0 or h2 < l2:
            continue
        gamma = math.log(h2 / l2) ** 2
        alpha = (math.sqrt(2.0 * beta) - math.sqrt(beta)) / _CS_DENOM - math.sqrt(gamma / _CS_DENOM)
        alpha = min(alpha, 1.0)
        s_t = 2.0 * (math.exp(alpha) - 1.0) / (1.0 + math.exp(alpha))
        s_raw[t] = max(0.0, s_t)

    if window <= 1:
        return s_raw
    return pd.Series(s_raw).rolling(window, min_periods=min(5, window)).mean().fillna(0.0).to_numpy()


def garman_klass_vol(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
) -> np.ndarray:
    """Single-bar Garman-Klass (1980) volatility sqrt(0.5*ln(H/L)^2 - (2*ln2-1)*ln(C/O)^2)."""
    o = np.asarray(open_, dtype=float)
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    safe = (o > 0) & (h > 0) & (l > 0) & (c > 0) & (h >= l)
    var = np.zeros(len(c), dtype=float)
    hl = np.log(h[safe] / l[safe])
    co = np.log(c[safe] / o[safe])
    coeff = 2.0 * math.log(2.0) - 1.0
    var[safe] = np.maximum(0.0, 0.5 * hl * hl - coeff * co * co)
    return np.sqrt(var)


def gk_base_compression(
    gk_bar: np.ndarray,
    base_start: int,
    base_end: int,
    leg_start: int,
    lookback: int = 14,
) -> float:
    """Garman-Klass base compression: mean GK vol inside base / pre-leg trailing GK vol."""
    pre_end = max(1, leg_start)
    pre_start = max(0, pre_end - lookback)
    pre_gk = float(np.mean(gk_bar[pre_start:pre_end])) if pre_end > pre_start else float("nan")
    if not np.isfinite(pre_gk) or pre_gk <= 1e-8:
        return 1.0
    base_gk = float(np.mean(gk_bar[base_start:base_end + 1]))
    return float(base_gk / pre_gk)
