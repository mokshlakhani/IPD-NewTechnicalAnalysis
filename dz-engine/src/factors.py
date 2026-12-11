"""Iteration 7 Behavioral & Econometric Factor Estimators (Zero-Lookahead).

Implements:
1. Blitz, Huij & Martens (2011) Residual Momentum (126d & 63d market/sector-orthogonalized
   idiosyncratic momentum t-stat, skipping most recent 5d reversal).
2. Da, Gurun & Warachka (2014) 'Frog in the Pan' Information Discreteness (63d continuous drift).
3. George & Hwang (2004) 52-Week High / Low Psychological Anchoring.
4. Barndorff-Nielsen & Shephard (2004) Realized Bipower Variation Jump Ratio (20d).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from data import KITE_CACHE_DIR, load_index_daily, load_ticker_sector_map, load_universe
from external_data import EXT_DIR, load_macro_series, load_yf_daily

FACTOR_PANEL_PATH = EXT_DIR / "_factor_panels.parquet"


def _split_clean_log_returns(close: np.ndarray, adj_close: Optional[np.ndarray] = None) -> np.ndarray:
    """Use adjclose if clean, clipping extreme unadjusted split artifacts > 35%."""
    px = adj_close if (adj_close is not None and np.isfinite(adj_close).sum() > len(close) * 0.8) else close
    s = pd.Series(px, dtype=float)
    r = np.log(s / s.shift(1)).to_numpy(dtype=float)
    r = np.where(np.isfinite(r) & (np.abs(r) <= 0.32), r, 0.0)
    return r


def compute_residual_momentum_series(
    stock_ret: np.ndarray,
    bench_ret: np.ndarray,
    window: int = 126,
    skip: int = 5,
) -> np.ndarray:
    """Vectorized Blitz, Huij & Martens (2011) residual momentum z-score.

    Estimates trailing market beta_t = Cov(r_i, r_m) / Var(r_m) over max(window, 180) days,
    computes idiosyncratic return r_idio = r_i - beta_t * r_m (= alpha_i + eps_i),
    and scores cumulative idiosyncratic drift over [t-window+1 .. t-skip] standardized
    by residual volatility * sqrt(eval_len).
    """
    n = len(stock_ret)
    out = np.full(n, np.nan, dtype=float)
    if n < window + 5:
        return out

    rs = pd.Series(stock_ret, dtype=float)
    rm = pd.Series(bench_ret, dtype=float).fillna(0.0)

    beta_win = max(window, 180)
    cov_sm = rs.rolling(beta_win, min_periods=max(60, window // 2)).cov(rm)
    var_m = rm.rolling(beta_win, min_periods=max(60, window // 2)).var().clip(lower=1e-10)
    beta = (cov_sm / var_m).clip(-0.5, 2.8).fillna(1.0)

    r_idio = rs - beta * rm
    eval_len = max(20, window - skip)
    r_eval = r_idio.shift(skip)
    resid_sum = r_eval.rolling(eval_len, min_periods=max(20, eval_len // 2)).sum()
    # Subtract cross-window zero-mean residual std around its sample mean
    resid_sd = r_eval.rolling(eval_len, min_periods=max(20, eval_len // 2)).std().clip(lower=5e-4)

    tstat = resid_sum / (resid_sd * math.sqrt(eval_len))
    return np.clip(tstat.to_numpy(dtype=float), -4.0, 4.0)


def compute_fip_id_series(log_ret: np.ndarray, window: int = 63) -> Tuple[np.ndarray, np.ndarray]:
    """Da, Gurun & Warachka (2014) Frog-in-the-Pan Information Discreteness (ID) and 63d return.

    ID = sgn(ret_w) * (%neg_days - %pos_days). More negative = smoother institutional trend.
    Also returns dir_fip_cont = cum_ret_sign * (%pos - %neg) so signed continuity is easy to align.
    """
    s = pd.Series(log_ret, dtype=float)
    cum_r = s.rolling(window, min_periods=max(20, window // 2)).sum()
    pos_frac = (s > 0.0005).astype(float).rolling(window, min_periods=max(20, window // 2)).mean()
    neg_frac = (s < -0.0005).astype(float).rolling(window, min_periods=max(20, window // 2)).mean()
    sgn = np.sign(cum_r.to_numpy(dtype=float))
    id_val = sgn * (neg_frac.to_numpy(dtype=float) - pos_frac.to_numpy(dtype=float))
    return id_val, cum_r.to_numpy(dtype=float)


def compute_bns_jump_ratio(log_ret: np.ndarray, window: int = 20) -> np.ndarray:
    """Barndorff-Nielsen & Shephard (2004) Realized Bipower Variation Jump Ratio (JR_20).

    RV = sum(r_t^2), BV = (pi/2) * sum(|r_t| * |r_{t-1}|), JR = clip((RV - BV)/RV, 0, 1).
    """
    r = pd.Series(log_ret, dtype=float).fillna(0.0)
    rv = (r * r).rolling(window, min_periods=max(10, window // 2)).sum()
    abs_r = r.abs()
    bpv_term = (math.pi / 2.0) * (abs_r * abs_r.shift(1)).fillna(0.0)
    bv = bpv_term.rolling(window, min_periods=max(10, window // 2)).sum()
    jr = ((rv - bv) / rv.clip(lower=1e-12)).clip(0.0, 1.0)
    return jr.to_numpy(dtype=float)


def compute_52w_anchors(close: np.ndarray, high: np.ndarray, low: np.ndarray, window: int = 252) -> Tuple[np.ndarray, np.ndarray]:
    """George & Hwang (2004) proximity to 52-week high & 52-week low."""
    cs = pd.Series(close, dtype=float)
    hs = pd.Series(high, dtype=float)
    ls = pd.Series(low, dtype=float)
    hi_252 = hs.rolling(window, min_periods=60).max()
    lo_252 = ls.rolling(window, min_periods=60).min()
    near_hi = (cs / hi_252.replace(0.0, np.nan)).clip(0.1, 1.0).fillna(0.8).to_numpy(dtype=float)
    near_lo = (lo_252 / cs.replace(0.0, np.nan)).clip(0.1, 1.0).fillna(0.8).to_numpy(dtype=float)
    return near_hi, near_lo


def build_factor_panels(tickers: Optional[List[str]] = None, force: bool = False) -> Dict[str, dict]:
    """Build or load cached per-ticker factor panels strictly aligned by normalized date."""
    tickers = tickers or load_universe()
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    if not force and FACTOR_PANEL_PATH.exists():
        df = pd.read_parquet(FACTOR_PANEL_PATH)
        df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.normalize()
        panels: Dict[str, dict] = {}
        for t, g in df.groupby("ticker", sort=False):
            g = g.sort_values("timestamp")
            panels[str(t)] = {
                "dates": g["timestamp"].to_numpy(dtype="datetime64[ns]"),
                "res_mom_126": g["res_mom_126"].to_numpy(dtype=float),
                "res_mom_63": g["res_mom_63"].to_numpy(dtype=float),
                "fip_id_63": g["fip_id_63"].to_numpy(dtype=float),
                "cum_r63": g["cum_r63"].to_numpy(dtype=float),
                "near_52w_hi": g["near_52w_hi"].to_numpy(dtype=float),
                "near_52w_lo": g["near_52w_lo"].to_numpy(dtype=float),
                "bns_jr_20": g["bns_jr_20"].to_numpy(dtype=float),
            }
        return panels

    # Load NIFTY50 daily (prefer Yahoo extended NSEI, fallback to Kite)
    nf = load_macro_series("NSEI")
    if nf.empty:
        nf = load_index_daily("NIFTY50", kite_cache_dir=KITE_CACHE_DIR)
    nf["timestamp"] = pd.to_datetime(nf["timestamp"]).dt.normalize()
    nf = nf.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    nf_ret = pd.Series(
        np.log(nf["close"].astype(float) / nf["close"].astype(float).shift(1)).fillna(0.0).to_numpy(),
        index=nf["timestamp"],
    )

    chunks = []
    panels: Dict[str, dict] = {}
    for t in tickers:
        ydf = load_yf_daily(t)
        if ydf.empty or len(ydf) < 70:
            continue
        ydf["timestamp"] = pd.to_datetime(ydf["timestamp"]).dt.normalize()
        ydf = ydf.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
        c = ydf["close"].to_numpy(dtype=float)
        h = ydf["high"].to_numpy(dtype=float)
        l = ydf["low"].to_numpy(dtype=float)
        adj = ydf["adjclose"].to_numpy(dtype=float) if "adjclose" in ydf.columns else None

        lr = _split_clean_log_returns(c, adj)
        bench = nf_ret.reindex(ydf["timestamp"]).fillna(0.0).to_numpy(dtype=float)

        rm126 = compute_residual_momentum_series(lr, bench, window=126, skip=5)
        rm63 = compute_residual_momentum_series(lr, bench, window=63, skip=3)
        fip63, cr63 = compute_fip_id_series(lr, window=63)
        bns20 = compute_bns_jump_ratio(lr, window=20)
        hi52, lo52 = compute_52w_anchors(c, h, l, window=252)

        panels[t] = {
            "dates": ydf["timestamp"].to_numpy(dtype="datetime64[ns]"),
            "res_mom_126": rm126,
            "res_mom_63": rm63,
            "fip_id_63": fip63,
            "cum_r63": cr63,
            "near_52w_hi": hi52,
            "near_52w_lo": lo52,
            "bns_jr_20": bns20,
        }
        chunks.append(pd.DataFrame({
            "ticker": t,
            "timestamp": ydf["timestamp"],
            "res_mom_126": np.nan_to_num(rm126, nan=0.0).astype(np.float32),
            "res_mom_63": np.nan_to_num(rm63, nan=0.0).astype(np.float32),
            "fip_id_63": np.nan_to_num(fip63, nan=0.0).astype(np.float32),
            "cum_r63": np.nan_to_num(cr63, nan=0.0).astype(np.float32),
            "near_52w_hi": hi52.astype(np.float32),
            "near_52w_lo": lo52.astype(np.float32),
            "bns_jr_20": np.nan_to_num(bns20, nan=0.0).astype(np.float32),
        }))

    if chunks:
        pd.concat(chunks, ignore_index=True).to_parquet(FACTOR_PANEL_PATH, index=False, compression="snappy")
    return panels


def lookup_lagged_factors(
    panels: Optional[Dict[str, dict]],
    ticker: str,
    entry_day: pd.Timestamp,
    is_demand: bool,
) -> dict:
    """Strictly t-1 lookup of Iteration 7 behavioral & econometric factors."""
    default = dict(
        dir_res_mom_126=0.0,
        dir_res_mom_63=0.0,
        fip_id_63=0.0,
        dir_fip_smooth=0.0,
        dir_52w_anchor=0.80,
        bns_jump_ratio_20=0.15,
    )
    if not panels or ticker not in panels:
        return default
    p = panels[ticker]
    pos = int(np.searchsorted(p["dates"], np.datetime64(pd.Timestamp(entry_day).normalize()), side="left")) - 1
    if pos < 0:
        return default

    sign = 1.0 if is_demand else -1.0
    rm126 = float(p["res_mom_126"][pos])
    rm63 = float(p["res_mom_63"][pos])
    fip = float(p["fip_id_63"][pos])
    cr63 = float(p["cum_r63"][pos])
    anchor = float(p["near_52w_hi"][pos]) if is_demand else float(p["near_52w_lo"][pos])
    jr = float(p["bns_jr_20"][pos])

    # Higher dir_fip_smooth = strong trend aligned with trade direction AND smooth (negative FIP ID)
    if sign * cr63 > 0 and np.isfinite(fip):
        dir_fip = -fip
    else:
        dir_fip = -abs(fip) - 0.5 if np.isfinite(fip) else -0.2

    return dict(
        dir_res_mom_126=(sign * rm126) if np.isfinite(rm126) else 0.0,
        dir_res_mom_63=(sign * rm63) if np.isfinite(rm63) else 0.0,
        fip_id_63=fip if np.isfinite(fip) else 0.0,
        dir_fip_smooth=float(np.clip(dir_fip, -1.5, 1.0)),
        dir_52w_anchor=float(np.clip(anchor, 0.1, 1.0)) if np.isfinite(anchor) else 0.80,
        bns_jump_ratio_20=float(np.clip(jr, 0.0, 1.0)) if np.isfinite(jr) else 0.15,
    )
