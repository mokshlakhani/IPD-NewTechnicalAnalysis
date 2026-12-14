"""Read-only API v2 blueprint connecting the React frontend to dz-engine data and math.

Uses 100% local cached Parquet/CSV data, results/iterations_v3 (with v2 fallback),
and frozen models in models/frozen_engine_v2/. Makes zero live Kite requests.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from flask import Blueprint, jsonify, request

from backtest import EngineSpec, _combo_configs
from breadth import load_or_build_breadth
from data import DEFAULT_FRAMES_DIR, build_frame, load_raw_frame, load_universe, resample_ohlc
from external_data import EXTENDED_FRAMES_DIR, load_yf_daily
from macro_regime import build_or_load_macro_regime
from meta_model import META_FEATURES, extract_meta_features
from meta_model_v2 import COMPACT_RMZ_FEATURES, extract_meta_v2_features
from sector_map import SECTORS
from stats import block_bootstrap_ci
from trained_engine import FROZEN_DIR, rmz_engine_spec
from zones import detect_zones

ROOT = Path(__file__).resolve().parent.parent
V3_DIR = ROOT / "results" / "iterations_v3"
TRADES_DIR = V3_DIR
DASH_PATH = TRADES_DIR / "dashboard_data.json"
LIVE_FRAMES_DIR = EXTENDED_FRAMES_DIR if EXTENDED_FRAMES_DIR.exists() else DEFAULT_FRAMES_DIR
EPOCH = pd.Timestamp("1970-01-01")

VALID_ITERS = ("iter0", "iter0b", "iter1", "iter2", "iter3", "iter4", "iter5", "iter6", "iter7", "iter8", "iter9", "iter10")
VALID_COMBOS = ("DIT15", "DIT60", "WIT", "MIT", "RMZ")
REPORT_COMBOS = ("DIT15", "WIT", "MIT", "RMZ")
DEFAULT_DAYS = {"15m": 25, "60m": 90, "2h": 180, "1d": 500}
INTERVAL_DEFAULT_COMBO = {"15m": "DIT15", "60m": "DIT60", "2h": "WIT", "1d": "MIT"}
COMBO_TF_LABELS: Dict[str, Tuple[str, Optional[str]]] = {
    "DIT15": ("15m", "Daily"),
    "DIT60": ("60m", "Daily"),
    "WIT": ("2h", "Weekly"),
    "MIT": ("Daily", "Monthly"),
    "RMZ": ("Daily", None),
}

FEATURE_LABELS: Dict[str, str] = {
    "log_cost_r": "Transaction cost (log R)",
    "cs_spread_20d": "Corwin-Schultz spread",
    "eff_cost_in_r": "Effective cost (R)",
    "amihud_illiq_20d": "Amihud 20d illiquidity",
    "vol_conviction": "Blume/GKM volume conviction",
    "legout_rvol": "Leg-out RVOL (20d)",
    "rvol_20d": "Daily RVOL (20d)",
    "yz_impulse_z": "YZ impulse Z",
    "yz_coil_ratio": "YZ coil ratio",
    "gk_compression": "GK base compression",
    "htf_yz_impulse_z": "HTF YZ impulse Z",
    "htf_base_to_leg": "HTF base / leg",
    "ltf_base_to_leg": "LTF base / leg",
    "ltf_base_count": "LTF base candles",
    "overlap_frac": "HTF / LTF overlap",
    "ltf_strength": "LTF leg-out strength",
    "log_zone_age": "Zone age (log bars)",
    "trend_aligned": "Trend aligned",
    "trend_vr4": "Trend VR(4)",
    "mkt_yz_vol_ratio": "Market YZ vol ratio",
    "barroso_vol_ratio": "Barroso 126d vol ratio",
    "dir_mkt_tsmom": "Market TSMOM (dir)",
    "dir_sector_rel_63": "Sector RS 63d (dir)",
    "dir_stock_rs_63": "Stock RS 63d (dir)",
    "dir_breadth_50": "NSE-500 breadth (dir)",
    "dm_crash_flag": "DM crash flag",
    "dir_res_mom_126": "Residual Momentum 126d",
    "dir_52w_anchor": "52-Week High anchor",
    "bns_jump_ratio_20": "BNS jump noise ratio",
    "vrp_z": "India VIX VRP (z-score)",
    "macro_stress_score": "Global/India macro stress",
    "is_demand": "Demand side",
    "rr_target": "Target R:R",
}

api_v2 = Blueprint("api_v2", __name__)

_UNIVERSE_CACHE: Optional[List[Dict[str, str]]] = None
_TRADES_CACHE: Dict[str, Tuple[float, pd.DataFrame]] = {}
_RESEARCH_CACHE: Optional[Tuple[float, dict]] = None
_HIST_CACHE: Dict[str, Tuple[float, pd.DataFrame]] = {}
_MACRO_CACHE: Optional[dict] = None


def _clean(val: Any, digits: Optional[int] = None) -> Any:
    if val is None:
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        f = float(val)
        if not math.isfinite(f):
            return None
        return round(f, digits) if digits is not None else f
    if pd.isna(val):
        return None
    return val


def _display_sector_map() -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for sector_name, tickers_str in SECTORS.items():
        for sym in tickers_str.split():
            mapping[sym.upper()] = sector_name
    return mapping


def _get_symbol_entries() -> List[Dict[str, str]]:
    global _UNIVERSE_CACHE
    if _UNIVERSE_CACHE is None:
        sec_map = _display_sector_map()
        entries: List[Dict[str, str]] = []
        for t in load_universe():
            sym = t[:-3] if t.endswith(".NS") else t
            entries.append({"symbol": sym, "name": sec_map.get(sym.upper(), sym)})
        _UNIVERSE_CACHE = entries
    return _UNIVERSE_CACHE


def _load_iter_df(iter_id: str) -> pd.DataFrame:
    path = TRADES_DIR / f"{iter_id}_trades.csv"
    mtime = path.stat().st_mtime
    cached = _TRADES_CACHE.get(iter_id)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    df = pd.read_csv(path)
    _TRADES_CACHE[iter_id] = (mtime, df)
    return df


def _load_history_df(iter_id: str = "iter8") -> pd.DataFrame:
    path = TRADES_DIR / f"{iter_id}_trades.csv"
    mtime = path.stat().st_mtime
    cached = _HIST_CACHE.get(str(path))
    if cached is not None and cached[0] == mtime:
        return cached[1]
    df = pd.read_csv(path)
    df = df[df["outcome"].isin(["win", "loss"])].reset_index(drop=True)
    _HIST_CACHE[str(path)] = (mtime, df)
    return df


def _chart_spec() -> EngineSpec:
    return EngineSpec(
        name="chart",
        compat_mode=False,
        strict_no_lookahead=True,
        pre_breakout_atr=True,
        split_guard=True,
        osler_cushion=True,
        dit15_min_strength=2,
        dit15_buffer_atr=0.2,
    )


def _sanitize_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    """Repair invalid OHLC envelopes (e.g. high < max(open, close)) and drop NaN/non-positive rows."""
    if df.empty:
        return df
    out = df[["timestamp", "open", "high", "low", "close"]].copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    for col in ("open", "high", "low", "close"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=["timestamp", "open", "high", "low", "close"])
    out = out[(out["open"] > 0) & (out["high"] > 0) & (out["low"] > 0) & (out["close"] > 0)]
    if out.empty:
        return out
    body_hi = np.maximum(out["open"].to_numpy(dtype=float), out["close"].to_numpy(dtype=float))
    body_lo = np.minimum(out["open"].to_numpy(dtype=float), out["close"].to_numpy(dtype=float))
    out["high"] = np.maximum(out["high"].to_numpy(dtype=float), body_hi)
    out["low"] = np.minimum(out["low"].to_numpy(dtype=float), body_lo)
    out = out.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
    return out


def _load_chart_frame(ticker: str, interval: str) -> pd.DataFrame:
    """Load and sanitize chart OHLC bars, filling split-stalled daily bars & latest intraday session."""
    if interval == "2h":
        raw60 = _sanitize_ohlc(load_raw_frame(ticker, "60m", frames_dir=LIVE_FRAMES_DIR))
        return resample_ohlc(raw60, "2h") if not raw60.empty else raw60

    df = _sanitize_ohlc(load_raw_frame(ticker, interval, frames_dir=LIVE_FRAMES_DIR))
    if df.empty or interval != "1d":
        return df

    # 1) If 1d cache stopped early due to a constant split factor vs Yahoo (e.g. CONCORDBIO, JSWDULUX, TECHM),
    # stitch post-cutoff Yahoo daily bars scaled by the exact verified overlap ratio so the chart is continuous.
    last_dt = pd.Timestamp(df["timestamp"].iloc[-1])
    if last_dt <= pd.Timestamp("2026-10-05"):
        y1d = load_yf_daily(ticker)
        if not y1d.empty:
            y1d = _sanitize_ohlc(y1d)
            ov = pd.merge(
                df.tail(25)[["timestamp", "close"]],
                y1d[["timestamp", "close"]],
                on="timestamp",
                suffixes=("_k", "_y"),
            )
            if len(ov) >= 10:
                ratios = (ov["close_k"] / ov["close_y"]).to_numpy(dtype=float)
                if ratios.min() > 0 and (ratios.max() / ratios.min() - 1.0) < 0.005:
                    scale = float(np.median(ratios))
                    add = y1d[y1d["timestamp"] > last_dt].copy()
                    if not add.empty:
                        for col in ("open", "high", "low", "close"):
                            add[col] = add[col] * scale
                        df = pd.concat([df, add], ignore_index=True)
                        df = df.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
                        last_dt = pd.Timestamp(df["timestamp"].iloc[-1])

    # 2) If 15m cache has a newer complete trading session (e.g. 2026-12-11) after 1d's last bar (2026-12-10),
    # synthesize that daily bar from 15m so Daily and intraday prices match seamlessly.
    df15 = _sanitize_ohlc(load_raw_frame(ticker, "15m", frames_dir=LIVE_FRAMES_DIR))
    if not df15.empty:
        d15_day = df15["timestamp"].dt.normalize()
        # Verify price continuity on the last daily bar before appending
        same_day = df15[d15_day == last_dt.normalize()]
        ratio_ok = True
        if not same_day.empty:
            c15 = float(same_day["close"].iloc[-1])
            c1d = float(df["close"].iloc[-1])
            ratio_ok = c1d > 0 and abs(c15 / c1d - 1.0) < 0.05
        newer = df15[d15_day > last_dt.normalize()]
        if ratio_ok and not newer.empty:
            extra_rows = []
            for day_ts, grp in newer.groupby(newer["timestamp"].dt.normalize()):
                if len(grp) >= 10:
                    extra_rows.append({
                        "timestamp": pd.Timestamp(day_ts),
                        "open": float(grp["open"].iloc[0]),
                        "high": float(grp["high"].max()),
                        "low": float(grp["low"].min()),
                        "close": float(grp["close"].iloc[-1]),
                    })
            if extra_rows:
                df = pd.concat([df, pd.DataFrame(extra_rows)], ignore_index=True)
                df = df.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
    return df


def _zone_to_dict(
    z: Any,
    fts: pd.Series,
    role: str,
    tf_label: str,
    is_entry: bool = False,
    fresh_override: Optional[bool] = None,
) -> Dict[str, Any]:
    f_at = pd.Timestamp(fts.iloc[z.leg_end_index])
    b_at = pd.Timestamp(fts.iloc[z.base_start_index])
    t_at = pd.Timestamp(z.tested_at_timestamp) if z.tested_at_timestamp is not None else None
    return {
        "role": role,
        "tf": tf_label,
        "type": z.type,
        "proximal": round(float(z.proximal_line), 4),
        "distal": round(float(z.distal_line), 4),
        "formed_at": f_at.strftime("%Y-%m-%d %H:%M"),
        "base_start": b_at.strftime("%Y-%m-%d %H:%M"),
        "tested_at": t_at.strftime("%Y-%m-%d %H:%M") if t_at is not None else None,
        "fresh": bool(z.fresh) if fresh_override is None else bool(fresh_override),
        "is_entry": bool(is_entry),
        "strength": int(z.strength),
        "yz_impulse_z": _clean(z.yz_impulse_z, 3),
        "yz_coil_ratio": _clean(z.yz_coil_ratio, 3),
        "osler_nudged": bool(z.osler_nudged),
    }


def _dedup_zones(zones: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out: List[Dict[str, Any]] = []
    for z in zones:
        key = (z["role"], z["type"], round(z["proximal"], 2), round(z["distal"], 2))
        if key not in seen:
            seen.add(key)
            out.append(z)
    return out


def _serialize_live_zones(
    z_list: list,
    frame_df: pd.DataFrame,
    role: str,
    tf_label: str,
    w_start: pd.Timestamp,
    w_end: pd.Timestamp,
    lo_price: float,
    hi_price: float,
    last_close: float,
    max_per_side: int = 2,
) -> List[Dict[str, Any]]:
    """Select balanced, relevant Demand & Supply zones near the visible price range."""
    if frame_df.empty or not z_list:
        return []
    fts = pd.to_datetime(frame_df["timestamp"])
    p_min = lo_price * 0.96
    p_max = hi_price * 1.04

    dem_fresh: List[Tuple[float, pd.Timestamp, Dict[str, Any]]] = []
    sup_fresh: List[Tuple[float, pd.Timestamp, Dict[str, Any]]] = []
    dem_tested: List[Tuple[float, pd.Timestamp, Dict[str, Any]]] = []
    sup_tested: List[Tuple[float, pd.Timestamp, Dict[str, Any]]] = []

    for z in z_list:
        f_at = pd.Timestamp(fts.iloc[z.leg_end_index])
        if f_at > w_end:
            continue
        t_at = pd.Timestamp(z.tested_at_timestamp) if z.tested_at_timestamp is not None else None
        prox = float(z.proximal_line)
        dist = float(z.distal_line)
        z_lo, z_hi = min(prox, dist), max(prox, dist)
        if z_hi < p_min or z_lo > p_max:
            continue

        # Tested zones are only relevant if tested recently inside the visible window
        if not z.fresh:
            if t_at is None or t_at < w_start:
                continue

        # Distance from current price to the proximal edge (0 if price is inside zone)
        if z_lo <= last_close <= z_hi:
            dist_pct = 0.0
        else:
            dist_pct = abs(prox - last_close) / max(1e-6, last_close)

        zd = _zone_to_dict(z, fts, role, tf_label)
        item = (dist_pct, f_at, zd)
        if z.type == "demand":
            if z.fresh:
                # Fresh demand should normally lie at or below current price (allow slight overshoot)
                if prox <= last_close * 1.03:
                    dem_fresh.append(item)
            else:
                dem_tested.append(item)
        else:
            if z.fresh:
                if prox >= last_close * 0.97:
                    sup_fresh.append(item)
            else:
                sup_tested.append(item)

    def _pick(fresh_list: list, tested_list: list, k: int) -> List[Dict[str, Any]]:
        if fresh_list:
            # Sort by closest to current price, tie-break by most recently formed
            fresh_list.sort(key=lambda x: (x[0], -x[1].value))
            return [x[2] for x in fresh_list[:k]]
        if tested_list:
            # Fall back to most recently formed tested zone in visible window (at most 1)
            tested_list.sort(key=lambda x: (-x[1].value, x[0]))
            return [tested_list[0][2]]
        return []

    picked = _pick(dem_fresh, dem_tested, max_per_side) + _pick(sup_fresh, sup_tested, max_per_side)
    return _dedup_zones(picked)


def _match_trade_zones(
    ltf_zones_raw: list,
    ltf_df: pd.DataFrame,
    htf_zones_raw: list,
    htf_df: Optional[pd.DataFrame],
    ltf_tf: str,
    htf_tf: Optional[str],
    e_ts: pd.Timestamp,
    trade_type: Optional[str],
    entry_price: Optional[float],
    stop_price: Optional[float],
    ltf_formed_ts: Optional[pd.Timestamp],
    htf_formed_ts: Optional[pd.Timestamp],
    lo_price: float,
    hi_price: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return the exact LTF entry zone and HTF zone for a historical trade, with zero future leakage."""
    ltf_out: List[Dict[str, Any]] = []
    htf_out: List[Dict[str, Any]] = []
    matched_ltf_obj = None

    if not ltf_df.empty and ltf_zones_raw:
        lts = pd.to_datetime(ltf_df["timestamp"])
        best_l = None
        best_score = 1e9
        for z in ltf_zones_raw:
            f_at = pd.Timestamp(lts.iloc[z.leg_end_index])
            if f_at > e_ts + pd.Timedelta(days=1):
                continue
            if trade_type and z.type != trade_type:
                continue
            score = 0.0
            if entry_price is not None and entry_price > 0:
                score += abs(float(z.proximal_line) - entry_price) / entry_price
            if stop_price is not None and stop_price > 0:
                score += abs(float(z.distal_line) - stop_price) / stop_price
            if ltf_formed_ts is not None:
                dt_days = abs((f_at - ltf_formed_ts).total_seconds()) / 86400.0
                if dt_days <= 2.0:
                    score *= 0.1
                else:
                    score += min(0.5, dt_days * 0.01)
            elif entry_price is None:
                # Fallback if only entry_time was passed: prefer zone tested at e_ts
                t_at = pd.Timestamp(z.tested_at_timestamp) if z.tested_at_timestamp is not None else None
                if t_at is not None and abs((t_at - e_ts).total_seconds()) <= 86400:
                    score = 0.001
                else:
                    score = abs((e_ts - f_at).total_seconds()) / 86400.0 + 1.0
            if score < best_score:
                best_score = score
                best_l = z

        if best_l is not None and (entry_price is None or abs(float(best_l.proximal_line) - entry_price) / max(1e-6, entry_price) < 0.015):
            matched_ltf_obj = best_l
            ltf_out.append(_zone_to_dict(best_l, lts, "ltf", ltf_tf, is_entry=True, fresh_override=True))

    # Synthesize exact entry zone fallback if upgraded detect_zones didn't emit a legacy/iter0 zone
    if not ltf_out and entry_price is not None and stop_price is not None and entry_price > 0 and stop_price > 0:
        ztype = trade_type or ("demand" if stop_price < entry_price else "supply")
        f_ts = ltf_formed_ts or e_ts
        ltf_out.append({
            "role": "ltf",
            "tf": ltf_tf,
            "type": ztype,
            "proximal": round(float(entry_price), 4),
            "distal": round(float(stop_price), 4),
            "formed_at": f_ts.strftime("%Y-%m-%d %H:%M"),
            "base_start": f_ts.strftime("%Y-%m-%d %H:%M"),
            "tested_at": e_ts.strftime("%Y-%m-%d %H:%M"),
            "fresh": True,
            "is_entry": True,
            "strength": 2,
            "yz_impulse_z": None,
            "yz_coil_ratio": None,
            "osler_nudged": False,
        })

    # Match exact HTF zone (when combo has an HTF layer)
    if htf_df is not None and not htf_df.empty and htf_zones_raw and htf_tf:
        hts = pd.to_datetime(htf_df["timestamp"])
        ref_prox = float(matched_ltf_obj.proximal_line) if matched_ltf_obj is not None else entry_price
        ref_dist = float(matched_ltf_obj.distal_line) if matched_ltf_obj is not None else stop_price
        ref_type = matched_ltf_obj.type if matched_ltf_obj is not None else trade_type
        best_h = None
        best_h_score = 1e9
        if ref_prox is not None and ref_dist is not None:
            l_lo, l_hi = min(ref_prox, ref_dist), max(ref_prox, ref_dist)
            for hz in htf_zones_raw:
                if ref_type and hz.type != ref_type:
                    continue
                hf_at = pd.Timestamp(hts.iloc[hz.leg_end_index])
                if hf_at > e_ts + pd.Timedelta(days=1):
                    continue
                h_lo, h_hi = min(float(hz.proximal_line), float(hz.distal_line)), max(float(hz.proximal_line), float(hz.distal_line))
                ov = (min(h_hi, l_hi) - max(h_lo, l_lo)) / max(1e-9, l_hi - l_lo)
                if ov < 0.10:
                    continue
                dt_days = abs((hf_at - htf_formed_ts).total_seconds()) / 86400.0 if htf_formed_ts is not None else 0.0
                score = (1.0 - ov) + dt_days * 0.02
                if score < best_h_score:
                    best_h_score = score
                    best_h = hz
        if best_h is not None:
            htf_out.append(_zone_to_dict(best_h, hts, "htf", htf_tf, is_entry=False, fresh_override=True))

    return _dedup_zones(ltf_out), _dedup_zones(htf_out)


def build_setup_insights(scored_df: pd.DataFrame, base3_model: dict, rmz_model: Optional[dict] = None) -> List[Dict[str, Any]]:
    """Compute nearest historical setups, feature contributions, and novelty for Base3 and RMZ setups."""
    if scored_df.empty:
        return []

    hist_df = _load_history_df("iter8" if (V3_DIR / "iter8_trades.csv").exists() else "iter4")
    if hist_df.empty:
        return [{"available": False, "reason": "No historical trades available."} for _ in range(len(scored_df))]

    # Precompute scaled matrices for Base3 (24f) and RMZ (10f)
    X_hist_b3_raw = extract_meta_features(hist_df)
    X_hist_b3_sc = base3_model["sc"].transform(base3_model["imp"].transform(X_hist_b3_raw))
    coef_b3 = np.asarray(base3_model["lr"].coef_[0], dtype=float)

    rmz_hist_mask = (hist_df["combo"].astype(str).str.upper() == "RMZ").to_numpy()
    has_rmz_branch = rmz_model is not None and rmz_hist_mask.any()
    if has_rmz_branch:
        hist_rmz_df = hist_df.iloc[np.flatnonzero(rmz_hist_mask)].reset_index(drop=True)
        X_hist_rmz_raw = extract_meta_v2_features(hist_rmz_df)[COMPACT_RMZ_FEATURES].astype(float)
        X_hist_rmz_sc = rmz_model["sc"].transform(rmz_model["imp"].transform(X_hist_rmz_raw))
        coef_rmz = np.asarray(rmz_model["lr"].coef_[0], dtype=float)

    def _loo_dist_map(X_sub: np.ndarray) -> np.ndarray:
        if len(X_sub) <= 1:
            return np.zeros(len(X_sub), dtype=float)
        dists_mat = np.linalg.norm(X_sub[:, None, :] - X_sub[None, :, :], axis=2)
        k_ref = min(10, len(X_sub) - 1)
        out = np.empty(len(X_sub), dtype=float)
        for r_i in range(len(X_sub)):
            row_d = np.delete(dists_mat[r_i], r_i)
            row_d.sort()
            out[r_i] = float(np.mean(row_d[:k_ref]))
        return out

    b3_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for c_name in ("DIT15", "WIT", "MIT"):
        mask = (hist_df["combo"].astype(str).str.upper() == c_name).to_numpy()
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            idx = np.arange(len(hist_df))
        X_sub = X_hist_b3_sc[idx]
        b3_cache[c_name] = (idx, X_sub, X_hist_b3_raw.iloc[idx].to_numpy(dtype=float), _loo_dist_map(X_sub))

    rmz_loo = _loo_dist_map(X_hist_rmz_sc) if has_rmz_branch else np.array([])
    rmz_raw_arr = X_hist_rmz_raw.to_numpy(dtype=float) if has_rmz_branch else np.empty((0, len(COMPACT_RMZ_FEATURES)))

    X_cand_b3_raw = extract_meta_features(scored_df)
    X_cand_b3_sc = base3_model["sc"].transform(base3_model["imp"].transform(X_cand_b3_raw))
    if has_rmz_branch:
        X_cand_rmz_raw = extract_meta_v2_features(scored_df)[COMPACT_RMZ_FEATURES].astype(float)
        X_cand_rmz_sc = rmz_model["sc"].transform(rmz_model["imp"].transform(X_cand_rmz_raw))

    insights: List[Dict[str, Any]] = []
    for i in range(len(scored_df)):
        c_name = str(scored_df["combo"].iloc[i]).upper()
        if c_name == "RMZ" and has_rmz_branch:
            ref_df = hist_rmz_df
            ref_idx = np.arange(len(hist_rmz_df))
            X_ref = X_hist_rmz_sc
            raw_ref = rmz_raw_arr
            loo_means = rmz_loo
            x_vec = X_cand_rmz_sc[i]
            raw_vec = X_cand_rmz_raw.iloc[i].to_numpy(dtype=float)
            coef = coef_rmz
            feat_names = COMPACT_RMZ_FEATURES
            model_desc = "Compact 10-feature L2 Logistic + OOF Inductive Venn-Abers Calibrator"
        else:
            ref_df = hist_df
            ref_idx, X_ref, raw_ref, loo_means = b3_cache.get(c_name, b3_cache["WIT"])
            x_vec = X_cand_b3_sc[i]
            raw_vec = X_cand_b3_raw.iloc[i].to_numpy(dtype=float)
            coef = coef_b3
            feat_names = META_FEATURES
            model_desc = "Uniqueness-weighted ensemble (70% L2 Logistic + 30% ExtraTrees) with Empirical-Bayes priors"

        dists = np.linalg.norm(X_ref - x_vec, axis=1)
        k = min(10, len(ref_idx))
        order = np.argsort(dists)[:k]
        mean_k_dist = float(np.mean(dists[order])) if k > 0 else 0.0
        novelty_pct = float(100.0 * np.mean(loo_means <= mean_k_dist)) if len(loo_means) else 50.0
        unusual = novelty_pct >= 95.0

        similar_rows: List[Dict[str, Any]] = []
        wins_count = 0
        r_vals: List[float] = []
        for pos in order:
            row = ref_df.iloc[ref_idx[pos]]
            is_win = 1 if str(row["outcome"]).lower() == "win" else 0
            wins_count += is_win
            r_val = float(row["r_net"]) if pd.notna(row.get("r_net")) else 0.0
            r_vals.append(r_val)
            yr = int(row["year"]) if pd.notna(row.get("year")) else 0
            similar_rows.append({
                "ticker": str(row["ticker"]),
                "entry_time": str(row["entry_time"]),
                "type": str(row["type"]),
                "win": is_win,
                "r": round(r_val, 3),
                "year": yr,
                "era": str(yr) if yr else str(row.get("split", "")),
                "distance": round(float(dists[pos]), 2),
            })

        contribs = x_vec * coef
        top_feat_idx = np.argsort(np.abs(contribs))[::-1][:8]
        features_list: List[Dict[str, Any]] = []
        for f_idx in top_feat_idx:
            fname = feat_names[f_idx]
            val = float(raw_vec[f_idx]) if np.isfinite(raw_vec[f_idx]) else 0.0
            col_ref = raw_ref[:, f_idx]
            col_ref = col_ref[np.isfinite(col_ref)]
            pct = float(100.0 * np.mean(col_ref <= val)) if len(col_ref) else 50.0
            features_list.append({
                "name": fname,
                "label": FEATURE_LABELS.get(fname, fname),
                "value": round(val, 4),
                "pct": round(pct, 1),
                "contribution": round(float(contribs[f_idx]), 4),
            })

        insights.append({
            "available": True,
            "model_desc": model_desc,
            "similar": similar_rows,
            "similar_win_rate": round(wins_count / max(1, len(similar_rows)), 4),
            "similar_avg_r": round(float(np.mean(r_vals)) if r_vals else 0.0, 3),
            "unusual": bool(unusual),
            "novelty_pct": round(novelty_pct, 1),
            "features": features_list,
        })

    return insights


def _build_macro_payload() -> dict:
    global _MACRO_CACHE
    if _MACRO_CACHE is not None:
        return _MACRO_CACHE
    mac = build_or_load_macro_regime(force=False)
    bdf, _ = load_or_build_breadth(frames_dir=LIVE_FRAMES_DIR)
    if mac.empty:
        _MACRO_CACHE = {"latest_macro": {}, "macro_regime_timeline": []}
        return _MACRO_CACHE

    sub_m = mac[mac.index >= pd.Timestamp("2021-01-01")].copy()
    if not bdf.empty:
        b_re = bdf.reindex(sub_m.index).ffill()
        sub_m["breadth_50dma"] = b_re["breadth_50dma"] * 100.0
        sub_m["barroso_vol_ratio"] = b_re["barroso_vol_ratio"]
        sub_m["dm_crash"] = b_re["dm_crash_flag"]
        sub_m["nifty_close"] = b_re["nifty_close"]
    wk = sub_m.resample("W-FRI").last().dropna(how="all")
    timeline = [
        {
            "date": idx.strftime("%Y-%m-%d"),
            "nifty": _clean(r.get("nifty_close"), 2),
            "india_vix": _clean(float(r["india_vix"]) * 100.0, 2) if pd.notna(r.get("india_vix")) else None,
            "nifty_rv20": _clean(float(r["nifty_rv20"]) * 100.0, 2) if pd.notna(r.get("nifty_rv20")) else None,
            "iv_rv_ratio": _clean(r.get("iv_rv_ratio"), 3),
            "vrp_z": _clean(r.get("vrp_z"), 3),
            "macro_stress_score": _clean(r.get("macro_stress_score"), 3),
            "fx_stress_21d": _clean(r.get("fx_stress_21d"), 2),
            "crude_shock_21d": _clean(r.get("crude_shock_21d"), 2),
            "breadth_50dma": _clean(r.get("breadth_50dma"), 1),
            "barroso_vol_ratio": _clean(r.get("barroso_vol_ratio"), 3),
            "dm_crash": int(r["dm_crash"]) if pd.notna(r.get("dm_crash")) else 0,
        }
        for idx, r in wk.iterrows()
    ]
    last_row = sub_m.iloc[-1]
    latest = {
        "as_of": pd.Timestamp(sub_m.index[-1]).strftime("%Y-%m-%d"),
        "nifty": _clean(last_row.get("nifty_close"), 2),
        "india_vix": _clean(float(last_row["india_vix"]) * 100.0, 2) if pd.notna(last_row.get("india_vix")) else None,
        "nifty_rv20": _clean(float(last_row["nifty_rv20"]) * 100.0, 2) if pd.notna(last_row.get("nifty_rv20")) else None,
        "iv_rv_ratio": _clean(last_row.get("iv_rv_ratio"), 2),
        "vrp_z": _clean(last_row.get("vrp_z"), 2),
        "macro_stress_score": _clean(last_row.get("macro_stress_score"), 2),
        "breadth_50dma": _clean(last_row.get("breadth_50dma"), 1),
        "barroso_vol_ratio": _clean(last_row.get("barroso_vol_ratio"), 2),
        "dm_crash": int(last_row["dm_crash"]) if pd.notna(last_row.get("dm_crash")) else 0,
    }
    _MACRO_CACHE = {"latest_macro": latest, "macro_regime_timeline": timeline}
    return _MACRO_CACHE


@api_v2.route("/api/health")
def api_health():
    tickers = _get_symbol_entries()
    return jsonify({
        "ok": True,
        "mode": "cached_extended_2026q4" if LIVE_FRAMES_DIR == EXTENDED_FRAMES_DIR else "cached",
        "universe": len(tickers),
        "dashboard": DASH_PATH.exists(),
        "frozen_models": (FROZEN_DIR / "manifest.json").exists(),
    })


@api_v2.route("/api/macro")
def api_macro():
    return jsonify(_build_macro_payload())


@api_v2.route("/api/symbols")
def api_symbols():
    q = (request.args.get("q") or "").strip().upper()
    try:
        limit = int(request.args.get("limit", 15))
    except ValueError:
        limit = 15
    limit = max(1, min(50, limit))

    entries = _get_symbol_entries()
    if q:
        prefix = [e for e in entries if e["symbol"].startswith(q)]
        seen = {e["symbol"] for e in prefix}
        contains = [e for e in entries if e["symbol"] not in seen and (q in e["symbol"] or q in e["name"].upper())]
        hits = (prefix + contains)[:limit]
    else:
        hits = entries[:limit]
    return jsonify(hits)


def _parse_optional_float(raw: Optional[str]) -> Optional[float]:
    if not raw:
        return None
    try:
        v = float(raw)
        return v if math.isfinite(v) and v > 0 else None
    except ValueError:
        return None


def _parse_optional_ts(raw: Optional[str]) -> Optional[pd.Timestamp]:
    if not raw or raw.lower() in ("nan", "none", "null"):
        return None
    try:
        t = pd.Timestamp(raw)
        return None if pd.isna(t) else t
    except Exception:
        return None


@api_v2.route("/api/candles")
def api_candles():
    raw_sym = (request.args.get("symbol") or "").strip().upper()
    if not raw_sym:
        return jsonify({"detail": "symbol query parameter is required"}), 400
    sym = raw_sym[:-3] if raw_sym.endswith(".NS") else raw_sym
    ticker = f"{sym}.NS"

    interval = (request.args.get("interval") or "15m").strip()
    if interval not in DEFAULT_DAYS:
        return jsonify({"detail": f"interval must be one of {sorted(DEFAULT_DAYS)}"}), 400

    try:
        days = int(request.args.get("days", DEFAULT_DAYS[interval]))
    except ValueError:
        days = DEFAULT_DAYS[interval]
    days = max(1, min(3000, days))

    combo_arg = (request.args.get("combo") or "").strip().upper()
    combo = combo_arg if combo_arg in VALID_COMBOS else INTERVAL_DEFAULT_COMBO[interval]
    entry_str = (request.args.get("entry_time") or "").strip()
    exit_ts = _parse_optional_ts(request.args.get("exit_time"))
    ltf_formed_ts = _parse_optional_ts(request.args.get("ltf_formed_at"))
    htf_formed_ts = _parse_optional_ts(request.args.get("htf_formed_at"))
    trade_type_raw = (request.args.get("trade_type") or "").strip().lower()
    trade_type = trade_type_raw if trade_type_raw in ("demand", "supply") else None
    entry_price = _parse_optional_float(request.args.get("entry_price"))
    stop_price = _parse_optional_float(request.args.get("stop"))

    df = _load_chart_frame(ticker, interval)
    if df.empty:
        return jsonify({"detail": f"{sym} is not in the cached NSE universe."}), 404

    ts = pd.to_datetime(df["timestamp"])
    e_ts = _parse_optional_ts(entry_str)
    if e_ts is not None:
        pos = int(ts.searchsorted(e_ts, side="left"))
        lo_i = max(0, pos - 120)
        if ltf_formed_ts is not None:
            f_pos = int(ts.searchsorted(ltf_formed_ts, side="left"))
            if pos - f_pos <= 240:
                lo_i = min(lo_i, max(0, f_pos - 20))
        hi_i = min(len(df), pos + 85)
        if exit_ts is not None:
            ex_pos = int(ts.searchsorted(exit_ts, side="right"))
            hi_i = max(hi_i, min(len(df), ex_pos + 35))
        if hi_i - lo_i > 480:
            hi_i = min(len(df), lo_i + 480)
        sub = df.iloc[lo_i:hi_i]
    else:
        last_ts = pd.Timestamp(ts.iloc[-1])
        cutoff = last_ts - pd.Timedelta(days=days)
        sub = df[ts >= cutoff]
        if sub.empty:
            sub = df.tail(220)
        if len(sub) > 500:
            sub = sub.tail(500)

    sub_ts = pd.to_datetime(sub["timestamp"])
    epochs = ((sub_ts - EPOCH) // pd.Timedelta("1s")).astype(int)
    candles = [
        {
            "time": int(t_sec),
            "open": round(float(o), 4),
            "high": round(float(h), 4),
            "low": round(float(lo), 4),
            "close": round(float(c), 4),
        }
        for t_sec, o, h, lo, c in zip(epochs, sub["open"], sub["high"], sub["low"], sub["close"])
    ]

    w_start = pd.Timestamp(sub_ts.iloc[0])
    w_end = pd.Timestamp(sub_ts.iloc[-1])
    lo_price = float(sub["low"].min())
    hi_price = float(sub["high"].max())
    last_close = float(sub["close"].iloc[-1])

    from strategies_v2 import _combo_v2_configs

    ltf_tf, htf_tf = COMBO_TF_LABELS.get(combo, (interval, None))
    if combo in ("RMZ", "DIT60"):
        fspec, htf_cfg, ltf_cfg = _combo_v2_configs(combo, rmz_engine_spec(LIVE_FRAMES_DIR))
    else:
        spec = _chart_spec()
        fspec, htf_cfg, ltf_cfg = _combo_configs(combo, spec)

    ltf_src_iv = "1d" if fspec["ltf"][0] == "daily" else (fspec["ltf"][2] or fspec["ltf"][1])
    ltf_df = _load_chart_frame(ticker, ltf_src_iv) if ltf_src_iv in ("15m", "60m", "2h", "1d") else _sanitize_ohlc(build_frame(ticker, *fspec["ltf"], frames_dir=LIVE_FRAMES_DIR))
    ltf_zones_raw = detect_zones(ltf_df, config=ltf_cfg, allow_wick_to_wick=True) if not ltf_df.empty else []

    htf_df = None
    htf_zones_raw: list = []
    if fspec.get("htf") is not None and htf_cfg is not None:
        htf_src, htf_native, htf_resample, htf_win = fspec["htf"]
        if htf_src == "daily" and htf_resample is None:
            htf_df = _load_chart_frame(ticker, "1d")
        elif htf_src == "daily" and htf_resample:
            d1_clean = _load_chart_frame(ticker, "1d")
            htf_df = resample_ohlc(d1_clean, htf_resample)
            if htf_win and len(htf_df) > htf_win:
                htf_df = htf_df.iloc[-htf_win:].reset_index(drop=True)
        else:
            htf_df = _sanitize_ohlc(build_frame(ticker, *fspec["htf"], frames_dir=LIVE_FRAMES_DIR))
        if htf_df is not None and not htf_df.empty:
            htf_zones_raw = detect_zones(htf_df, config=htf_cfg, allow_wick_to_wick=False)

    if e_ts is not None:
        ltf_zones, htf_zones = _match_trade_zones(
            ltf_zones_raw=ltf_zones_raw,
            ltf_df=ltf_df,
            htf_zones_raw=htf_zones_raw,
            htf_df=htf_df,
            ltf_tf=ltf_tf,
            htf_tf=htf_tf,
            e_ts=e_ts,
            trade_type=trade_type,
            entry_price=entry_price,
            stop_price=stop_price,
            ltf_formed_ts=ltf_formed_ts,
            htf_formed_ts=htf_formed_ts,
            lo_price=lo_price,
            hi_price=hi_price,
        )
    else:
        ltf_zones = _serialize_live_zones(
            ltf_zones_raw, ltf_df, "ltf", ltf_tf, w_start, w_end, lo_price, hi_price, last_close, max_per_side=2,
        )
        # If strict Daily LTF yielded zero zones (e.g. INFY on 1d), fall back to Daily structural zones so chart isn't empty
        if interval == "1d" and not ltf_zones and not ltf_df.empty:
            _, dit15_htf_cfg, _ = _combo_configs("DIT15", _chart_spec())
            fallback_raw = detect_zones(ltf_df, config=dit15_htf_cfg, allow_wick_to_wick=False)
            ltf_zones = _serialize_live_zones(
                fallback_raw, ltf_df, "ltf", "Daily", w_start, w_end, lo_price, hi_price, last_close, max_per_side=2,
            )
        htf_zones = (
            _serialize_live_zones(
                htf_zones_raw, htf_df, "htf", htf_tf, w_start, w_end, lo_price, hi_price, last_close, max_per_side=1,
            )
            if (htf_df is not None and htf_tf)
            else []
        )
        # On Daily charts, if Monthly HTF had no zone near price, also check Weekly HTF so HTF context is present
        if interval == "1d" and combo != "RMZ" and not htf_zones:
            w_fspec, w_htf_cfg, _ = _combo_v2_configs("W1D", rmz_engine_spec(LIVE_FRAMES_DIR))
            d1_clean = _load_chart_frame(ticker, "1d")
            w_df = resample_ohlc(d1_clean, "W")
            if len(w_df) > 600:
                w_df = w_df.iloc[-600:].reset_index(drop=True)
            if not w_df.empty and w_htf_cfg is not None:
                w_raw = detect_zones(w_df, config=w_htf_cfg, allow_wick_to_wick=False)
                htf_zones = _serialize_live_zones(
                    w_raw, w_df, "htf", "Weekly", w_start, w_end, lo_price, hi_price, last_close, max_per_side=1,
                )

    return jsonify({
        "symbol": sym,
        "ticker": ticker,
        "interval": interval,
        "combo": combo,
        "as_of": pd.Timestamp(ts.iloc[-1]).strftime("%Y-%m-%d %H:%M"),
        "candles": candles,
        "ltf_zones": ltf_zones,
        "htf_zones": htf_zones,
    })


@api_v2.route("/api/trades")
def api_trades():
    combo = (request.args.get("combo") or "all").strip().lower()
    if combo not in ("dit15", "wit", "mit", "rmz", "all"):
        return jsonify({"combo": combo, "iter": "iter10", "source": None, "total": 0, "rows": [], "error": f"Unknown combo '{combo}'."}), 400

    iter_id = (request.args.get("iter") or "iter10").strip().lower()
    if iter_id not in VALID_ITERS:
        return jsonify({"combo": combo, "iter": iter_id, "source": None, "total": 0, "rows": [], "error": f"Unknown iteration '{iter_id}'."}), 400

    try:
        limit = int(request.args.get("limit", 500))
    except ValueError:
        limit = 500
    limit = max(1, min(2000, limit))

    source_name = f"{iter_id}_trades.csv"
    if not (TRADES_DIR / source_name).exists():
        return jsonify({"combo": combo, "iter": iter_id, "source": source_name, "total": 0, "rows": [], "error": f"{source_name} not found."})

    df = _load_iter_df(iter_id)
    if combo != "all":
        df = df[df["combo"].astype(str).str.upper() == combo.upper()]
    if "entry_time" in df.columns:
        df = df.sort_values("entry_time", ascending=False)

    total = int(len(df))
    sub = df.head(limit)
    rows: List[Dict[str, Any]] = []
    for _, rec in sub.iterrows():
        ep = _clean(rec.get("entry_price"), 4)
        fp = _clean(rec.get("fill_price"), 4) or ep
        sp = _clean(rec.get("stop"), 4)
        tp = _clean(rec.get("target"), 4)
        rr_t = _clean(rec.get("rr_target"), 2)
        rg = _clean(rec.get("r_gross"), 4)
        outcome_val = _clean(rec.get("outcome"))
        ztype = str(_clean(rec.get("type")) or "").lower()
        exit_price = None
        if fp is not None and sp is not None:
            risk = abs(float(fp) - float(sp))
            sign = 1.0 if ztype == "demand" else -1.0
            if outcome_val == "loss" and rg is not None and abs(float(rg) + 1.0) < 1e-4:
                exit_price = round(float(sp), 4)
            elif outcome_val == "win" and tp is not None and rg is not None and rr_t is not None and abs(float(rg) - float(rr_t)) < 0.02:
                exit_price = round(float(tp), 4)
            elif rg is not None and risk > 0:
                exit_price = round(float(fp) + sign * float(rg) * risk, 4)
            elif outcome_val == "win" and tp is not None:
                exit_price = round(float(tp), 4)
            elif outcome_val == "loss":
                exit_price = round(float(sp), 4)

        rows.append({
            "ticker": _clean(rec.get("ticker")),
            "combo": _clean(rec.get("combo")),
            "sector": _clean(rec.get("sector")),
            "type": _clean(rec.get("type")),
            "entry_time": _clean(rec.get("entry_time")),
            "fill_time": _clean(rec.get("fill_time")),
            "exit_time": _clean(rec.get("exit_time_eff")),
            "entry_price": ep,
            "fill_price": fp,
            "stop": sp,
            "target": tp,
            "exit_price": exit_price,
            "exit_detail": _clean(rec.get("exit_detail")),
            "rr_target": rr_t,
            "outcome": outcome_val,
            "r": _clean(rec.get("r_net"), 4),
            "r_net": _clean(rec.get("r_net"), 4),
            "r_gross": rg,
            "rs_net": _clean(rec.get("rs_net"), 2),
            "sim_rs_net": _clean(rec.get("sim_rs_net"), 2),
            "split": _clean(rec.get("split")),
            "year": _clean(rec.get("year")),
            "htf_formed_at": _clean(rec.get("htf_formed_at")),
            "ltf_formed_at": _clean(rec.get("ltf_formed_at")),
            "p_hat": _clean(rec.get("p_hat"), 4),
            "p_va": _clean(rec.get("p_va"), 4),
            "va_uncert": _clean(rec.get("va_uncert"), 4),
            "exp_net_r": _clean(rec.get("exp_net_r"), 4),
            "kelly_frac": _clean(rec.get("kelly_frac"), 4),
            "trend_state": _clean(rec.get("trend_state")),
            "cost_in_r": _clean(rec.get("cost_in_r"), 4),
            "yz_impulse_z": _clean(rec.get("yz_impulse_z"), 3),
            "overlap_frac": _clean(rec.get("overlap_frac"), 3),
            "legout_rvol": _clean(rec.get("legout_rvol"), 2),
            "vol_conviction": _clean(rec.get("vol_conviction"), 3),
            "dir_res_mom_126": _clean(rec.get("dir_res_mom_126"), 3),
            "dir_52w_anchor": _clean(rec.get("dir_52w_anchor"), 3),
            "bns_jump_ratio_20": _clean(rec.get("bns_jump_ratio_20"), 3),
            "vrp_z": _clean(rec.get("vrp_z"), 3),
            "macro_stress_score": _clean(rec.get("macro_stress_score"), 3),
            "gz_surplus_mult": _clean(rec.get("gz_surplus_mult"), 3),
            "sim_scale": _clean(rec.get("sim_scale"), 3),
        })

    return jsonify({
        "combo": combo,
        "iter": iter_id,
        "source": source_name,
        "total": total,
        "rows": rows,
        "error": None,
    })


def _summarize_combo_slice(sub: pd.DataFrame, combo_label: str) -> Dict[str, Any]:
    n = int(len(sub))
    if n == 0:
        return {
            "combo": combo_label, "n": 0, "wins": 0, "win_pct": 0.0,
            "ci_lo": None, "ci_hi": None, "gross_r": None, "net_r": None, "net_rs": 0.0,
        }
    wins = int((sub["outcome"] == "win").sum())
    win_pct = round(100.0 * wins / n, 1)
    if n >= 2:
        lo, hi = block_bootstrap_ci(sub, "win_rate", reps=2000, seed=42)
        ci_lo = int(round(lo)) if math.isfinite(lo) else None
        ci_hi = int(round(hi)) if math.isfinite(hi) else None
    else:
        ci_lo, ci_hi = None, None
    return {
        "combo": combo_label,
        "n": n,
        "wins": wins,
        "win_pct": win_pct,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "gross_r": round(float(sub["r_gross"].mean()), 3),
        "net_r": round(float(sub["r_net"].mean()), 3),
        "net_rs": round(float(sub["rs_net"].sum()), 2),
    }


@api_v2.route("/api/research")
def api_research():
    global _RESEARCH_CACHE
    if not DASH_PATH.exists():
        return jsonify({"error": "dashboard_data.json not found"}), 404

    mtime = DASH_PATH.stat().st_mtime
    if _RESEARCH_CACHE is not None and _RESEARCH_CACHE[0] == mtime:
        return jsonify(_RESEARCH_CACHE[1])

    dash = json.loads(DASH_PATH.read_text(encoding="utf-8"))
    dash.pop("trades", None)

    combo_windows: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    avail_iters = [i for i in ("iter0", "iter0b", "iter4", "iter5", "iter8", "iter9", "iter10") if (TRADES_DIR / f"{i}_trades.csv").exists()]
    for iter_id in avail_iters:
        df = _load_iter_df(iter_id)
        df_res = df[df["outcome"].isin(["win", "loss"])].copy()
        win_map: Dict[str, List[Dict[str, Any]]] = {}
        for wkey, mask in (
            ("wf_2023_2025", (df_res["year"] >= 2023) & (df_res["year"] <= 2025)),
            ("holdout_2026", df_res["year"] == 2026),
            ("combined_2023_2026", df_res["year"] >= 2023),
        ):
            w_df = df_res[mask]
            rows = [_summarize_combo_slice(w_df[w_df["combo"] == c], c) for c in REPORT_COMBOS]
            rows.append(_summarize_combo_slice(w_df, "ALL"))
            win_map[wkey] = rows
        combo_windows[iter_id] = win_map

    df4 = _load_iter_df("iter4")
    df4_oos = df4[df4["outcome"].isin(["win", "loss"]) & (df4["year"] >= 2023)]
    df5 = _load_iter_df("iter5")
    df5_oos = df5[df5["outcome"].isin(["win", "loss"]) & (df5["year"] >= 2023)]
    df8 = _load_iter_df("iter8") if (TRADES_DIR / "iter8_trades.csv").exists() else df4
    df8_res = df8[df8["outcome"].isin(["win", "loss"])]
    df10 = _load_iter_df("iter10") if (TRADES_DIR / "iter10_trades.csv").exists() else df5
    df10_oos = df10[df10["outcome"].isin(["win", "loss"]) & (df10["year"] >= 2023)]

    # Recompute iter10 yearly progression using true GZ-compounded sim_rs_net so it does not duplicate iter9
    if "yearly_progression" in dash and not df10_oos.empty:
        fixed_yearly = []
        for yrow in dash["yearly_progression"]:
            yr = int(yrow["year"])
            sub10 = df10_oos[df10_oos["year"] == yr]
            new_row = dict(yrow)
            if not sub10.empty:
                pnl_col = "sim_rs_net" if "sim_rs_net" in sub10.columns else "rs_net"
                new_row["iter10"] = {
                    "n": int(len(sub10)),
                    "win_pct": round(100.0 * float((sub10["outcome"] == "win").mean()), 1),
                    "net_r": round(float(sub10["r_net"].mean()), 3),
                    "net_rs": round(float(sub10[pnl_col].sum()), 2),
                }
            fixed_yearly.append(new_row)
        dash["yearly_progression"] = fixed_yearly

    pool_accounting = {
        "candidates": int(len(df4_oos)),
        "kept": int(len(df5_oos)),
        "dropped": int(len(df4_oos) - len(df5_oos)),
        "iter10_candidates": int(len(df8_res[df8_res["year"] >= 2023])),
        "iter10_kept": int(len(df10_oos)),
        "iter10_dropped": int(len(df8_res[df8_res["year"] >= 2023]) - len(df10_oos)),
    }

    history_by_strategy: Dict[str, Dict[str, Any]] = {}
    for c in REPORT_COMBOS:
        sub = df8_res[df8_res["combo"] == c]
        history_by_strategy[c] = {
            "n": int(len(sub)),
            "win_rate": round(float((sub["outcome"] == "win").mean()), 4) if len(sub) else 0.0,
            "avg_r": round(float(sub["r_net"].mean()), 3) if len(sub) else 0.0,
        }

    rmz_weights: List[Dict[str, Any]] = []
    frozen_p = FROZEN_DIR / "iter10_pre2026.joblib"
    if frozen_p.exists():
        art = joblib.load(frozen_p)
        rm_coefs = pd.Series(art["rmz_model"]["lr"].coef_[0], index=COMPACT_RMZ_FEATURES)
        rmz_weights = [
            {"feature": f, "label": FEATURE_LABELS.get(f, f), "lr_weight": round(float(rm_coefs[f]), 4)}
            for f in rm_coefs.abs().sort_values(ascending=False).index
        ]

    audit_path = V3_DIR / "independent_audit.json"
    independent_audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else None
    macro_payload = _build_macro_payload()

    payload = {
        **dash,
        "combo_windows": combo_windows,
        "pool_accounting": pool_accounting,
        "history_rows": int(len(df8_res)),
        "history_by_strategy": history_by_strategy,
        "rmz_feature_weights": rmz_weights,
        "independent_audit": independent_audit,
        "latest_macro": macro_payload["latest_macro"],
        "macro_regime_timeline": macro_payload["macro_regime_timeline"],
    }
    _RESEARCH_CACHE = (mtime, payload)
    return jsonify(payload)
