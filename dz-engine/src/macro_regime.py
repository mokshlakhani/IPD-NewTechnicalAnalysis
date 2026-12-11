"""Iteration 8 India VIX Variance Risk Premium (VRP) & Global Macro Regime Engine.

Implements:
1. Bollerslev, Tauchen & Zhou (2009) India VIX Variance Risk Premium (IV^2 - RV^2).
2. Rey (2015) Global Financial Cycle & Emerging Market Stress:
   USD/INR FX depreciation shock, Brent Crude shock, CBOE VIX stress, S&P 500 TSMOM,
   and NIFTY Bank vs NIFTY 50 domestic credit leadership.

All indicators are strictly indexed by NSE trading day and queried via t-1 `searchsorted(left) - 1`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from external_data import EXT_DIR, load_all_macro
from volatility import yang_zhang_vol

MACRO_REGIME_PATH = EXT_DIR / "_macro_regime.parquet"


def _rolling_z(s: pd.Series, window: int = 252, min_p: int = 40) -> pd.Series:
    m = s.rolling(window, min_periods=min_p).mean()
    sd = s.rolling(window, min_periods=min_p).std().replace(0.0, np.nan)
    return ((s - m) / sd).clip(-3.5, 3.5).fillna(0.0)


def build_or_load_macro_regime(force: bool = False) -> pd.DataFrame:
    """Build daily macro regime table from cached external Yahoo Finance series."""
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    if not force and MACRO_REGIME_PATH.exists():
        df = pd.read_parquet(MACRO_REGIME_PATH)
        df.index = pd.to_datetime(df.index)
        return df

    macro = load_all_macro()
    if "NSEI" not in macro or macro["NSEI"].empty:
        return pd.DataFrame()

    nf = macro["NSEI"].copy()
    nf["timestamp"] = pd.to_datetime(nf["timestamp"]).dt.normalize()
    nf = nf.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    idx = pd.DatetimeIndex(nf["timestamp"], name="timestamp")

    # Realized 20d annualized NIFTY volatility via Yang-Zhang
    yz20 = yang_zhang_vol(
        nf["open"].to_numpy(dtype=float),
        nf["high"].to_numpy(dtype=float),
        nf["low"].to_numpy(dtype=float),
        nf["close"].to_numpy(dtype=float),
        window=20,
        annualize=True,
        bars_per_year=252.0,
    )
    nf_rv20 = pd.Series(yz20, index=idx).bfill().clip(lower=0.05)

    def _close_on(name: str, fallback_val: float = 1.0) -> pd.Series:
        if name not in macro or macro[name].empty:
            return pd.Series(fallback_val, index=idx, dtype=float)
        d = macro[name].copy()
        d["timestamp"] = pd.to_datetime(d["timestamp"]).dt.normalize()
        d = d.sort_values("timestamp").drop_duplicates("timestamp")
        s = pd.Series(d["close"].to_numpy(dtype=float), index=pd.DatetimeIndex(d["timestamp"]))
        return s.reindex(idx).ffill().bfill()

    iv = (_close_on("INDIAVIX", 15.0) / 100.0).clip(lower=0.06, upper=0.90)
    usdinr = _close_on("USDINR", 80.0)
    brent = _close_on("BRENT", 75.0)
    spx = _close_on("SPX", 4500.0)
    usvix = (_close_on("USVIX", 18.0) / 100.0).clip(lower=0.08, upper=0.90)
    bank = _close_on("NSEBANK", 45000.0)
    nsei_c = pd.Series(nf["close"].to_numpy(dtype=float), index=idx)

    # 1. Bollerslev, Tauchen & Zhou (2009) India VIX Variance Risk Premium
    india_vrp = (iv ** 2) - (nf_rv20 ** 2)
    iv_rv_ratio = (iv / nf_rv20).clip(0.4, 3.0)
    vrp_z = _rolling_z(india_vrp, window=252, min_p=40)
    vix_term_stress = (iv / iv.rolling(126, min_periods=30).median().clip(lower=0.06)).clip(0.5, 3.0).fillna(1.0)

    # 2. Global Financial Cycle & India macro risk factors
    fx_ret21 = usdinr.pct_change(21).fillna(0.0)
    crude_ret21 = np.log(brent / brent.shift(21)).fillna(0.0)
    global_vix_ratio = (usvix / usvix.rolling(126, min_periods=30).median().clip(lower=0.08)).clip(0.5, 3.5).fillna(1.0)
    spx_ret21 = spx.pct_change(21).fillna(0.0)
    spx_vol21 = np.log(spx / spx.shift(1)).rolling(21, min_periods=10).std().fillna(0.01) * np.sqrt(252.0)
    spx_tsmom_21d = (spx_ret21 * (252.0 / 21.0) / spx_vol21.clip(lower=0.05)).clip(-2.5, 2.5).fillna(0.0)

    bank_rel_21d = (bank.pct_change(21) - nsei_c.pct_change(21)).clip(-0.25, 0.25).fillna(0.0)

    z_vix = _rolling_z(vix_term_stress, 252, 40)
    z_fx = _rolling_z(fx_ret21, 252, 40)
    z_crude = _rolling_z(crude_ret21, 252, 40)
    z_gvix = _rolling_z(global_vix_ratio, 252, 40)
    macro_stress_score = (0.35 * z_vix + 0.25 * z_fx + 0.20 * z_crude + 0.20 * z_gvix).clip(-3.0, 3.5)

    out = pd.DataFrame({
        "india_vix": iv,
        "nifty_rv20": nf_rv20,
        "india_vrp": india_vrp,
        "iv_rv_ratio": iv_rv_ratio,
        "vrp_z": vrp_z,
        "vix_term_stress": vix_term_stress,
        "fx_stress_21d": z_fx,
        "crude_shock_21d": z_crude,
        "global_vix_ratio": global_vix_ratio,
        "spx_tsmom_21d": spx_tsmom_21d,
        "bank_nifty_rs_21d": bank_rel_21d,
        "macro_stress_score": macro_stress_score,
    }, index=idx)
    out.to_parquet(MACRO_REGIME_PATH, compression="snappy")
    return out


def lookup_lagged_macro(macro_df: Optional[pd.DataFrame], entry_day: pd.Timestamp) -> dict:
    """Strictly t-1 lookup of India VRP & Global Macro indicators prior to entry_day."""
    default = dict(
        india_vix=0.15,
        iv_rv_ratio=1.05,
        vrp_z=0.0,
        vix_term_stress=1.0,
        fx_stress_21d=0.0,
        crude_shock_21d=0.0,
        spx_tsmom_21d=0.0,
        bank_nifty_rs_21d=0.0,
        macro_stress_score=0.0,
    )
    if macro_df is None or macro_df.empty:
        return default
    pos = int(macro_df.index.searchsorted(pd.Timestamp(entry_day).normalize(), side="left")) - 1
    if pos < 0:
        return default
    row = macro_df.iloc[pos]
    return {k: (float(row[k]) if (k in row and pd.notna(row[k])) else default[k]) for k in default}
