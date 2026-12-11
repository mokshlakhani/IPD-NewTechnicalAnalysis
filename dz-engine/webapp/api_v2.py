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
from data import DEFAULT_FRAMES_DIR, build_frame, load_raw_frame, load_universe
from external_data import EXTENDED_FRAMES_DIR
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
VALID_COMBOS = ("DIT15", "WIT", "MIT", "RMZ")
DEFAULT_DAYS = {"15m": 20, "60m": 90, "2h": 180, "1d": 500}
INTERVAL_DEFAULT_COMBO = {"15m": "DIT15", "60m": "WIT", "2h": "WIT", "1d": "RMZ"}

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


def _serialize_visible_zones(
    z_list: list,
    frame_df: pd.DataFrame,
    role: str,
    w_start: pd.Timestamp,
    w_end: pd.Timestamp,
    lo_price: float,
    hi_price: float,
    max_items: int,
) -> List[Dict[str, Any]]:
    if frame_df.empty or not z_list:
        return []
    fts = pd.to_datetime(frame_df["timestamp"])
    p_min = lo_price * 0.92
    p_max = hi_price * 1.08
    out: List[Dict[str, Any]] = []
    for z in z_list:
        f_at = pd.Timestamp(fts.iloc[z.leg_end_index])
        b_at = pd.Timestamp(fts.iloc[z.base_start_index])
        t_at = pd.Timestamp(z.tested_at_timestamp) if z.tested_at_timestamp is not None else None
        if f_at > w_end:
            continue
        if t_at is not None and t_at < w_start - pd.Timedelta(days=10):
            continue
        if role == "ltf" and f_at < w_start - pd.Timedelta(days=60):
            continue
        prox = float(z.proximal_line)
        dist = float(z.distal_line)
        if min(prox, dist) < p_min or max(prox, dist) > p_max:
            continue
        out.append({
            "role": role,
            "type": z.type,
            "proximal": round(prox, 4),
            "distal": round(dist, 4),
            "formed_at": f_at.strftime("%Y-%m-%d %H:%M"),
            "base_start": b_at.strftime("%Y-%m-%d %H:%M"),
            "tested_at": t_at.strftime("%Y-%m-%d %H:%M") if t_at is not None else None,
            "fresh": bool(z.fresh),
            "strength": int(z.strength),
            "yz_impulse_z": _clean(z.yz_impulse_z, 3),
            "yz_coil_ratio": _clean(z.yz_coil_ratio, 3),
            "osler_nudged": bool(z.osler_nudged),
        })
    fresh_only = [z for z in out if z["fresh"]]
    picked = fresh_only if fresh_only else out
    return picked[-max_items:]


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

    if interval == "2h":
        df = build_frame(ticker, "intraday", "60m", "2h", None, frames_dir=LIVE_FRAMES_DIR)
    else:
        df = load_raw_frame(ticker, interval, frames_dir=LIVE_FRAMES_DIR)

    if df.empty:
        return jsonify({"detail": f"{sym} is not in the cached NSE universe."}), 404

    ts = pd.to_datetime(df["timestamp"])
    if entry_str:
        e_ts = pd.Timestamp(entry_str)
        pos = int(ts.searchsorted(e_ts, side="left"))
        lo_i = max(0, pos - 140)
        hi_i = min(len(df), pos + 100)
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

    if combo == "RMZ":
        from strategies_v2 import _combo_v2_configs
        fspec, _, ltf_cfg = _combo_v2_configs("RMZ", rmz_engine_spec(LIVE_FRAMES_DIR))
        ltf_df = build_frame(ticker, *fspec["ltf"], frames_dir=LIVE_FRAMES_DIR)
        ltf_zones_raw = detect_zones(ltf_df, config=ltf_cfg, allow_wick_to_wick=True) if not ltf_df.empty else []
        ltf_zones = _serialize_visible_zones(ltf_zones_raw, ltf_df, "ltf", w_start, w_end, lo_price, hi_price, max_items=3)
        htf_zones = []
    else:
        spec = _chart_spec()
        fspec, htf_cfg, ltf_cfg = _combo_configs(combo, spec)
        ltf_df = build_frame(ticker, *fspec["ltf"], frames_dir=LIVE_FRAMES_DIR)
        htf_df = build_frame(ticker, *fspec["htf"], frames_dir=LIVE_FRAMES_DIR)
        ltf_zones_raw = detect_zones(ltf_df, config=ltf_cfg, allow_wick_to_wick=True) if not ltf_df.empty else []
        htf_zones_raw = detect_zones(htf_df, config=htf_cfg, allow_wick_to_wick=False) if not htf_df.empty else []
        ltf_zones = _serialize_visible_zones(ltf_zones_raw, ltf_df, "ltf", w_start, w_end, lo_price, hi_price, max_items=2)
        htf_zones = _serialize_visible_zones(htf_zones_raw, htf_df, "htf", w_start, w_end, lo_price, hi_price, max_items=1)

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
        rows.append({
            "ticker": _clean(rec.get("ticker")),
            "combo": _clean(rec.get("combo")),
            "sector": _clean(rec.get("sector")),
            "type": _clean(rec.get("type")),
            "entry_time": _clean(rec.get("entry_time")),
            "entry_price": _clean(rec.get("entry_price"), 4),
            "stop": _clean(rec.get("stop"), 4),
            "target": _clean(rec.get("target"), 4),
            "rr_target": _clean(rec.get("rr_target"), 2),
            "outcome": _clean(rec.get("outcome")),
            "r": _clean(rec.get("r_net"), 4),
            "r_net": _clean(rec.get("r_net"), 4),
            "r_gross": _clean(rec.get("r_gross"), 4),
            "rs_net": _clean(rec.get("rs_net"), 2),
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
            rows = [_summarize_combo_slice(w_df[w_df["combo"] == c], c) for c in VALID_COMBOS]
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

    pool_accounting = {
        "candidates": int(len(df4_oos)),
        "kept": int(len(df5_oos)),
        "dropped": int(len(df4_oos) - len(df5_oos)),
        "iter10_candidates": int(len(df8_res[df8_res["year"] >= 2023])),
        "iter10_kept": int(len(df10_oos)),
        "iter10_dropped": int(len(df8_res[df8_res["year"] >= 2023]) - len(df10_oos)),
    }

    history_by_strategy: Dict[str, Dict[str, Any]] = {}
    for c in VALID_COMBOS:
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
