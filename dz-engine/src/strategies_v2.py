"""Iterations 6-10 Extended Multi-Timeframe Backtester & New Institutional Strategies.

Adds on top of src/backtest.py (leaving baseline backtest.py untouched for Iter 0-5 parity):
  - Combo 4: `W1D` (Weekly HTF -> Weekly Trend -> Daily LTF institutional swing).
  - Combo 5: `RMZ` (Residual-Momentum Institutional Base Pullback: Blitz-Huij-Martens +
    Da-Gurun-Warachka FIP + George-Hwang 52W High/Low + Volume Conviction + BNS Jump Filter).
  - Candidate Combo 6: `DIT60` (Daily HTF -> 2h Trend -> 60m LTF).
  - Strictly lagged t-1 enrichment with:
      Iter 6: Amihud illiquidity, GKM RVOL, Blume base dry-up / legout volume conviction, Gap-Guard.
      Iter 7: Residual Momentum 126d/63d, FIP ID 63d, 52W Anchor, BNS Jump Ratio 20d.
      Iter 8: India VIX VRP, FX/Crude/Global VIX Macro Stress, BankNifty leadership, VRP-adaptive exits.
  - Pre-2021 conservative daily-bar training corpus (2016-2020 flagged `is_hist_daily=True`,
    strictly excluded from 2023-2026 OOS evaluation).
"""
from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backtest import BASE_RISK_RS, CAPITAL_PER_COMBO, COST_ROUND_TRIP, _lookup_lagged_regime, scan_start_for_combo
from breadth import load_or_build_breadth, lookup_lagged_breadth, lookup_lagged_stock_rs
from data import (
    DEFAULT_FRAMES_DIR,
    KITE_CACHE_DIR,
    build_frame,
    crosses_split,
    get_split_dates,
    has_frame,
    load_all_sector_indices,
    load_cached_1m_windows,
    load_raw_frame,
    load_ticker_sector_map,
    load_universe,
)
from exits import daily_replay_conservative, replay_trade_offline
from external_data import EXTENDED_FRAMES_DIR, load_macro_series
from factors import build_factor_panels, lookup_lagged_factors
from macro_regime import build_or_load_macro_regime, lookup_lagged_macro
from matching import build_trend_context, match_zones, query_trend
from microstructure import corwin_schultz_spread, garman_klass_vol, gk_base_compression
from volatility import build_all_regime_tables
from volume_micro import build_volume_panels, compute_zone_volume_conviction, lookup_lagged_volume
from zones import LTF_ENTRY_CONFIG, MONTHLY_CONFIG, TREND_ZONE_CONFIG, WEEKLY_CONFIG, ZoneConfig, detect_zones, make_v2_config

DAILY_ELIGIBLE_COMBOS = {"MIT", "W1D", "RMZ"}


@dataclass
class EngineV2Spec:
    name: str
    entry_from: str = "2021-01-01"
    include_hist_daily_pre2021: bool = False  # if True, runs DAILY_ELIGIBLE_COMBOS back to hist_from on conservative daily bars
    hist_from: str = "2016-01-01"
    frames_dir: Path = DEFAULT_FRAMES_DIR
    # Zone geometry & matching (matches Iter 2-4 defaults)
    compat_mode: bool = False
    strict_no_lookahead: bool = True
    pre_breakout_atr: bool = True
    true_wick_half_body: bool = False
    osler_cushion: bool = True
    split_guard: bool = True
    dit15_min_strength: int = 2
    dit15_buffer_atr: float = 0.2
    dit15_strict_htf: bool = True
    dit15_htf_cap_ratio: Optional[float] = 0.6
    wit_htf_cap_ratio: Optional[float] = 0.6
    w1d_htf_cap_ratio: Optional[float] = 0.65
    w1d_buffer_atr: float = 0.15
    w1d_rr: float = 2.5
    dit60_rr: float = 2.5
    rmz_rr: float = 2.5
    mit_rr: float = 3.0
    # Microstructure & Factor Filters
    max_cost_in_r: Optional[float] = 0.28
    max_cs_spread: Optional[float] = 0.012
    min_dir_stock_rs: Optional[float] = -0.10
    min_vol_conviction: Optional[float] = None
    max_amihud: Optional[float] = None
    max_bns_jr: Optional[float] = None
    # RMZ Strategy parameters (strictly t-1!)
    rmz_res_mom_min: float = 0.85
    rmz_52w_min: float = 0.85
    rmz_fip_max: float = 0.05
    rmz_legout_rvol_min: float = 1.15
    rmz_bns_max: float = 0.45
    rmz_max_cost_r: float = 0.25
    rmz_allow_supply: bool = True
    rmz_require_trend_align: bool = True
    dedup_rmz_against_daily: bool = True
    # Execution & Exits
    gap_slippage_pct: float = 0.0015
    max_gap_into_zone_frac: Optional[float] = None
    regime_adaptive_rr: bool = True
    vrp_adaptive_rr: bool = False
    macro_defensive_rr: bool = False
    be_trigger_r: float = 0.0
    be_lock_r: float = 0.0
    be_combos: Tuple[str, ...] = ("MIT", "W1D", "RMZ")
    scale_out_r: float = 0.0
    scale_frac: float = 0.5
    max_hold_by_combo: Optional[Dict[str, Optional[int]]] = None
    horizon_by_combo: Optional[Dict[str, int]] = None
    apply_trend_filter: bool = True


def _combo_v2_configs(combo: str, spec: EngineV2Spec) -> Tuple[dict, Optional[ZoneConfig], ZoneConfig]:
    c = combo.upper()
    if c == "DIT15":
        fspec = dict(htf=("daily", "1d", None, None), trend=("intraday", "60m", "2h", None), ltf=("intraday", "15m", None, None), trend_tf="2h", rr=2.0)
        htf_cfg = make_v2_config(WEEKLY_CONFIG, "htf", "dit15", strict_htf=spec.dit15_strict_htf, legout_beyond_base_wick=True,
                                 htf_base_to_leg_cap=spec.dit15_htf_cap_ratio, compat_mode=spec.compat_mode,
                                 true_wick_half_body=spec.true_wick_half_body, pre_breakout_atr=spec.pre_breakout_atr, osler_cushion=False)
        ltf_cfg = make_v2_config(LTF_ENTRY_CONFIG, "ltf", "dit15", distal_buffer_atr=spec.dit15_buffer_atr, compat_mode=spec.compat_mode,
                                 true_wick_half_body=spec.true_wick_half_body, pre_breakout_atr=spec.pre_breakout_atr, osler_cushion=spec.osler_cushion)
        return fspec, htf_cfg, ltf_cfg

    if c == "DIT60":
        fspec = dict(htf=("daily", "1d", None, None), trend=("intraday", "60m", "2h", None), ltf=("intraday", "60m", None, None), trend_tf="2h", rr=spec.dit60_rr)
        htf_cfg = make_v2_config(WEEKLY_CONFIG, "htf", "dit15", strict_htf=True, legout_beyond_base_wick=True,
                                 htf_base_to_leg_cap=0.70, compat_mode=spec.compat_mode,
                                 true_wick_half_body=spec.true_wick_half_body, pre_breakout_atr=spec.pre_breakout_atr, osler_cushion=False)
        ltf_cfg = make_v2_config(LTF_ENTRY_CONFIG, "ltf", "wit", distal_buffer_atr=0.15, compat_mode=spec.compat_mode,
                                 true_wick_half_body=spec.true_wick_half_body, pre_breakout_atr=spec.pre_breakout_atr, osler_cushion=spec.osler_cushion)
        return fspec, htf_cfg, ltf_cfg

    if c == "WIT":
        fspec = dict(htf=("daily", "1d", "W", 400), trend=("daily", "1d", None, None), ltf=("intraday", "60m", "2h", None), trend_tf="1d", rr=2.0)
        htf_cfg = make_v2_config(WEEKLY_CONFIG, "htf", "wit", strict_htf=False, legout_beyond_base_wick=False,
                                 htf_base_to_leg_cap=spec.wit_htf_cap_ratio, compat_mode=spec.compat_mode,
                                 true_wick_half_body=spec.true_wick_half_body, pre_breakout_atr=spec.pre_breakout_atr, osler_cushion=False)
        ltf_cfg = make_v2_config(LTF_ENTRY_CONFIG, "ltf", "wit", distal_buffer_atr=0.1, compat_mode=spec.compat_mode,
                                 true_wick_half_body=spec.true_wick_half_body, pre_breakout_atr=spec.pre_breakout_atr, osler_cushion=spec.osler_cushion)
        return fspec, htf_cfg, ltf_cfg

    if c == "MIT":
        fspec = dict(htf=("daily", "1d", "ME", None), trend=("daily", "1d", "W", 400), ltf=("daily", "1d", None, None), trend_tf="W", rr=spec.mit_rr)
        htf_cfg = make_v2_config(MONTHLY_CONFIG, "htf", "mit", strict_htf=False, legout_beyond_base_wick=True,
                                 htf_base_to_leg_cap=None, compat_mode=spec.compat_mode,
                                 true_wick_half_body=spec.true_wick_half_body, pre_breakout_atr=spec.pre_breakout_atr, osler_cushion=False)
        ltf_cfg = make_v2_config(LTF_ENTRY_CONFIG, "ltf", "mit", distal_buffer_atr=0.1, compat_mode=spec.compat_mode,
                                 true_wick_half_body=spec.true_wick_half_body, pre_breakout_atr=spec.pre_breakout_atr, osler_cushion=spec.osler_cushion)
        return fspec, htf_cfg, ltf_cfg

    if c == "W1D":
        fspec = dict(htf=("daily", "1d", "W", 600), trend=("daily", "1d", "W", 600), ltf=("daily", "1d", None, None), trend_tf="W", rr=spec.w1d_rr)
        htf_cfg = make_v2_config(WEEKLY_CONFIG, "htf", "wit", strict_htf=False, legout_beyond_base_wick=True,
                                 htf_base_to_leg_cap=spec.w1d_htf_cap_ratio, compat_mode=spec.compat_mode,
                                 true_wick_half_body=spec.true_wick_half_body, pre_breakout_atr=spec.pre_breakout_atr, osler_cushion=False)
        ltf_cfg = make_v2_config(LTF_ENTRY_CONFIG, "ltf", "mit", distal_buffer_atr=spec.w1d_buffer_atr, compat_mode=spec.compat_mode,
                                 true_wick_half_body=spec.true_wick_half_body, pre_breakout_atr=spec.pre_breakout_atr, osler_cushion=spec.osler_cushion)
        return fspec, htf_cfg, ltf_cfg

    if c == "RMZ":
        fspec = dict(htf=None, trend=("daily", "1d", "W", 600), ltf=("daily", "1d", None, None), trend_tf="W", rr=spec.rmz_rr)
        ltf_cfg = make_v2_config(LTF_ENTRY_CONFIG, "ltf", "mit", distal_buffer_atr=0.15, compat_mode=spec.compat_mode,
                                 true_wick_half_body=spec.true_wick_half_body, pre_breakout_atr=spec.pre_breakout_atr, osler_cushion=spec.osler_cushion)
        return fspec, None, ltf_cfg

    raise ValueError(f"Unknown combo: {combo}")


_V2_STATE: dict = {}


def _init_v2_worker(spec, regime_tables, sector_map, breadth_df, rs_ex63, rs_ex21, vol_panels, factor_panels, macro_df):
    _V2_STATE["spec"] = spec
    _V2_STATE["regime"] = regime_tables
    _V2_STATE["sector_map"] = sector_map
    _V2_STATE["breadth"] = breadth_df
    _V2_STATE["rs_ex63"] = rs_ex63
    _V2_STATE["rs_ex21"] = rs_ex21
    _V2_STATE["vol_panels"] = vol_panels
    _V2_STATE["factor_panels"] = factor_panels
    _V2_STATE["macro_df"] = macro_df


def _process_v2_ticker(args: Tuple[str, Tuple[str, ...]]) -> List[dict]:
    ticker, combos = args
    spec: EngineV2Spec = _V2_STATE["spec"]
    regime_tables = _V2_STATE["regime"]
    sector_map = _V2_STATE["sector_map"]
    breadth_df = _V2_STATE["breadth"]
    rs_ex63 = _V2_STATE["rs_ex63"]
    rs_ex21 = _V2_STATE["rs_ex21"]
    vol_panels = _V2_STATE["vol_panels"]
    factor_panels = _V2_STATE["factor_panels"]
    macro_df = _V2_STATE["macro_df"]
    fdir = spec.frames_dir

    split_dates = get_split_dates(ticker, frames_dir=fdir)
    df_1d = load_raw_frame(ticker, "1d", frames_dir=fdir)
    if not df_1d.empty:
        d1_ts = pd.to_datetime(df_1d["timestamp"]).dt.normalize().to_numpy(dtype="datetime64[ns]")
        d1_cs = corwin_schultz_spread(
            df_1d["high"].to_numpy(dtype=float),
            df_1d["low"].to_numpy(dtype=float),
            df_1d["close"].to_numpy(dtype=float),
            window=20,
        )
        arrays_1d = (
            d1_ts,
            df_1d["open"].to_numpy(dtype=float),
            df_1d["high"].to_numpy(dtype=float),
            df_1d["low"].to_numpy(dtype=float),
            df_1d["close"].to_numpy(dtype=float),
        )
    else:
        d1_ts = np.array([], dtype="datetime64[ns]")
        d1_cs = np.array([], dtype=float)
        arrays_1d = (d1_ts,) + (np.array([], dtype=float),) * 4

    df_15m = load_raw_frame(ticker, "15m", frames_dir=fdir)
    arrays_15m = (
        (
            pd.to_datetime(df_15m["timestamp"]).to_numpy(dtype="datetime64[ns]"),
            df_15m["open"].to_numpy(dtype=float),
            df_15m["high"].to_numpy(dtype=float),
            df_15m["low"].to_numpy(dtype=float),
            df_15m["close"].to_numpy(dtype=float),
        )
        if not df_15m.empty
        else (np.array([], dtype="datetime64[ns]"),) + (np.array([], dtype=float),) * 4
    )
    arrays_1m = None
    loaded_1m = False

    vp = vol_panels.get(ticker) if vol_panels else None
    sec_folder = sector_map.get(ticker, "")
    nifty_reg = regime_tables.get("NIFTY50")
    sec_reg = regime_tables.get(sec_folder) if sec_folder else None

    entry_from_15m = pd.Timestamp(spec.entry_from)
    hist_from_ts = pd.Timestamp(spec.hist_from)
    cutoff_15m = pd.Timestamp("2021-01-01")

    seen_daily_keys = set()
    rows: List[dict] = []

    # Process standard HTF-matched combos before RMZ so RMZ can deduplicate cleanly
    ordered_combos = [c for c in combos if c.upper() != "RMZ"] + [c for c in combos if c.upper() == "RMZ"]

    for combo in ordered_combos:
        cu = combo.upper()
        fspec, htf_cfg, ltf_cfg = _combo_v2_configs(cu, spec)
        ltf_df = build_frame(ticker, *fspec["ltf"], frames_dir=fdir)
        if len(ltf_df) < 20:
            continue

        trend_ctx = None
        if spec.apply_trend_filter and fspec["trend"] is not None:
            trend_df = build_frame(ticker, *fspec["trend"], frames_dir=fdir)
            if len(trend_df) < 20:
                continue
            trend_zones = detect_zones(trend_df, config=TREND_ZONE_CONFIG, allow_wick_to_wick=False)
            trend_ctx = build_trend_context(trend_df, trend_zones, trend_tf=fspec["trend_tf"], strict_no_lookahead=spec.strict_no_lookahead)

        ltf_zones = detect_zones(ltf_df, config=ltf_cfg, allow_wick_to_wick=True)
        if not ltf_zones:
            continue

        ltf_ts_arr = pd.to_datetime(ltf_df["timestamp"]).to_numpy()

        if cu == "RMZ":
            # Single-TF Institutional Residual Momentum Daily Zones (gated by t-1 academic factors)
            matches = []
            for lz in ltf_zones:
                if lz.tested_at_index is None:
                    continue
                if lz.type == "supply" and not spec.rmz_allow_supply:
                    continue
                et = pd.Timestamp(ltf_ts_arr[lz.tested_at_index])
                tr_state, vr4_val, er_val = query_trend(trend_ctx, et) if trend_ctx is not None else ("sideways", np.nan, np.nan)
                if spec.rmz_require_trend_align and tr_state is not None:
                    if lz.type == "demand" and tr_state == "down":
                        continue
                    if lz.type == "supply" and tr_state == "up":
                        continue
                matches.append({
                    "type": lz.type,
                    "htf_zone": lz,
                    "ltf_zone": lz,
                    "htf_formed_at": pd.Timestamp(ltf_ts_arr[lz.leg_end_index]),
                    "htf_base_start_at": pd.Timestamp(ltf_ts_arr[lz.base_start_index]),
                    "ltf_proximal": lz.proximal_line,
                    "ltf_distal": lz.distal_line,
                    "ltf_formed_at": pd.Timestamp(ltf_ts_arr[lz.leg_end_index]),
                    "overlap_frac_of_ltf": 1.0,
                    "ltf_tested_at_index": lz.tested_at_index,
                    "trend_state_at_entry": tr_state,
                    "trend_vr4": vr4_val,
                    "trend_er": er_val,
                    "zone_age_bars": int(lz.tested_at_index - lz.leg_end_index),
                })
        else:
            htf_df = build_frame(ticker, *fspec["htf"], frames_dir=fdir)
            if len(htf_df) < 20:
                continue
            htf_zones = detect_zones(htf_df, config=htf_cfg, allow_wick_to_wick=False)
            if not htf_zones:
                continue
            matches = match_zones(htf_zones, htf_df, ltf_zones, ltf_df, trend_ctx=trend_ctx, apply_trend_filter=spec.apply_trend_filter)

        ltf_gk = garman_klass_vol(
            ltf_df["open"].to_numpy(dtype=float),
            ltf_df["high"].to_numpy(dtype=float),
            ltf_df["low"].to_numpy(dtype=float),
            ltf_df["close"].to_numpy(dtype=float),
        )
        rr = float(fspec["rr"])
        horizon_days = (spec.horizon_by_combo or {}).get(cu, 90)
        max_hold = (spec.max_hold_by_combo or {}).get(cu)
        min_start = hist_from_ts if (spec.include_hist_daily_pre2021 and cu in DAILY_ELIGIBLE_COMBOS) else entry_from_15m

        for m in matches:
            e_idx = m["ltf_tested_at_index"]
            if e_idx is None:
                continue
            entry_time = pd.Timestamp(ltf_ts_arr[e_idx])
            if entry_time < min_start:
                continue
            is_hist_daily = entry_time < cutoff_15m
            if is_hist_daily and (not spec.include_hist_daily_pre2021 or cu not in DAILY_ELIGIBLE_COMBOS):
                continue

            lz = m["ltf_zone"]
            hz = m["htf_zone"]
            if cu == "DIT15" and lz.strength < spec.dit15_min_strength:
                continue

            ed = entry_time.normalize()
            ztype = m["type"]

            # Deduplicate RMZ if identical MIT or W1D daily zone setup already exists on same (ticker, day, side)
            if cu == "RMZ" and spec.dedup_rmz_against_daily:
                if (ed, ztype) in seen_daily_keys:
                    continue

            entry_price = float(m["ltf_proximal"])
            stop = float(m["ltf_distal"])
            risk = abs(entry_price - stop)
            if risk <= 0 or entry_price <= 0:
                continue
            risk_pct = risk / entry_price
            cost_in_r = COST_ROUND_TRIP / risk_pct

            cost_cap = spec.rmz_max_cost_r if cu == "RMZ" else spec.max_cost_in_r
            if cost_cap is not None and cost_in_r > cost_cap:
                continue

            ed_np = np.datetime64(ed)
            cs_pos = int(np.searchsorted(d1_ts, ed_np, side="left")) - 1 if len(d1_ts) > 0 else -1
            cs_spread_val = float(d1_cs[cs_pos]) if cs_pos >= 0 else 0.002
            if spec.max_cs_spread is not None and cs_spread_val > spec.max_cs_spread:
                continue

            # Strictly t-1 academic lookups
            mkt_sig = _lookup_lagged_regime(nifty_reg, ed)
            sec_sig = _lookup_lagged_regime(sec_reg, ed) if sec_reg is not None else None
            b_sig = lookup_lagged_breadth(breadth_df, ed)
            ex63_val, ex21_val = lookup_lagged_stock_rs(rs_ex63, rs_ex21, ticker, ed)
            is_dem = (ztype == "demand")
            sign = 1.0 if is_dem else -1.0
            dir_stock_rs_63 = sign * ex63_val

            if spec.min_dir_stock_rs is not None and dir_stock_rs_63 < spec.min_dir_stock_rs:
                continue

            # Iteration 6: Volume microstructure (strictly < entry_day)
            rvol_20d, amihud_20d = lookup_lagged_volume(vol_panels, ticker, ed)
            if vp is not None:
                b_dry, l_rv, v_conv = compute_zone_volume_conviction(
                    vp["dates"], vp["vol"], vp["rvol20"],
                    pd.Timestamp(ltf_ts_arr[lz.base_start_index]),
                    pd.Timestamp(ltf_ts_arr[lz.base_end_index]),
                    pd.Timestamp(ltf_ts_arr[lz.leg_start_index]),
                    pd.Timestamp(ltf_ts_arr[lz.leg_end_index]),
                    ed,
                )
            else:
                b_dry, l_rv, v_conv = 1.0, 1.0, 0.0

            if spec.min_vol_conviction is not None and v_conv < spec.min_vol_conviction:
                continue
            if spec.max_amihud is not None and amihud_20d > spec.max_amihud:
                continue

            # Iteration 7: Behavioral & econometric factors (strictly t-1)
            f_sig = lookup_lagged_factors(factor_panels, ticker, ed, is_demand=is_dem)
            if spec.max_bns_jr is not None and f_sig["bns_jump_ratio_20"] > spec.max_bns_jr:
                continue

            if cu == "RMZ":
                if f_sig["dir_res_mom_126"] < spec.rmz_res_mom_min:
                    continue
                if f_sig["dir_52w_anchor"] < spec.rmz_52w_min:
                    continue
                if f_sig["fip_id_63"] > spec.rmz_fip_max:
                    continue
                if l_rv < spec.rmz_legout_rvol_min:
                    continue
                if f_sig["bns_jump_ratio_20"] > spec.rmz_bns_max:
                    continue

            # Iteration 8: India VIX VRP & global macro stress (strictly t-1)
            mac = lookup_lagged_macro(macro_df, ed)

            shares = min(int(BASE_RISK_RS // risk), int(CAPITAL_PER_COMBO // entry_price))
            if shares <= 0:
                continue

            sec_rel_63 = (sec_sig["ret63"] - mkt_sig["ret63"]) if sec_sig is not None else 0.0
            dir_sec_rel = sign * sec_rel_63
            dir_mkt_tsmom = sign * mkt_sig["tsmom"]
            vr4_val = m["trend_vr4"]

            rr_use = rr
            if spec.regime_adaptive_rr:
                if (np.isfinite(vr4_val) and vr4_val >= 1.05) and dir_mkt_tsmom > 0.25:
                    rr_use = rr + 0.5
                elif (np.isfinite(vr4_val) and vr4_val < 0.85) and dir_mkt_tsmom < -0.15:
                    rr_use = max(1.5, rr - 0.25)

            if spec.vrp_adaptive_rr:
                # Bollerslev-Tauchen-Zhou positive VRP boost on aligned directional setups; trim in macro shock
                if mac["iv_rv_ratio"] >= 1.15 and dir_mkt_tsmom > 0.15 and mac["macro_stress_score"] < 0.75:
                    rr_use = min(4.0, rr_use + 0.35)
                elif spec.macro_defensive_rr and mac["macro_stress_score"] > 1.25:
                    rr_use = max(1.5, rr_use - 0.35)

            target = entry_price + rr_use * risk if is_dem else entry_price - rr_use * risk
            s_start = scan_start_for_combo(cu, entry_time)

            if is_hist_daily:
                rep = daily_replay_conservative(
                    arrays_1d, ztype, entry_price, stop, target, ed + pd.Timedelta(days=1),
                    horizon_days=max(horizon_days, 120),
                    max_hold_days=max_hold,
                    gap_slippage_pct=spec.gap_slippage_pct,
                    max_gap_into_zone_frac=spec.max_gap_into_zone_frac,
                )
            else:
                if not loaded_1m:
                    df_1m = load_cached_1m_windows(ticker, kite_cache_dir=KITE_CACHE_DIR)
                    arrays_1m = (
                        (
                            pd.to_datetime(df_1m["timestamp"]).to_numpy(dtype="datetime64[ns]"),
                            df_1m["open"].to_numpy(dtype=float),
                            df_1m["high"].to_numpy(dtype=float),
                            df_1m["low"].to_numpy(dtype=float),
                            df_1m["close"].to_numpy(dtype=float),
                        )
                        if not df_1m.empty
                        else (np.array([], dtype="datetime64[ns]"),) + (np.array([], dtype=float),) * 4
                    )
                    loaded_1m = True

                use_be = spec.be_trigger_r if (spec.be_trigger_r > 0 and cu in spec.be_combos) else 0.0
                rep = replay_trade_offline(
                    arrays_15m, arrays_1m, ztype, entry_price, stop, target, s_start,
                    horizon_days=horizon_days, max_hold_days=max_hold,
                    gap_slippage_pct=spec.gap_slippage_pct,
                    be_trigger_r=use_be, be_lock_r=spec.be_lock_r,
                    scale_out_r=spec.scale_out_r if cu in spec.be_combos else 0.0,
                    scale_frac=spec.scale_frac,
                    max_gap_into_zone_frac=spec.max_gap_into_zone_frac,
                )

            split_hit = crosses_split(
                split_dates,
                m["htf_base_start_at"],
                rep["exit_time"] if rep["exit_time"] is not None else entry_time,
            )
            if spec.split_guard and split_hit:
                continue

            if cu in ("MIT", "W1D"):
                seen_daily_keys.add((ed, ztype))

            r_gross = float(rep["r"]) if rep["r"] is not None else np.nan
            unit_rs = shares * risk
            pos_cost = shares * entry_price
            rs_gross = r_gross * unit_rs if np.isfinite(r_gross) else np.nan
            cost_rs = COST_ROUND_TRIP * pos_cost
            rs_net = rs_gross - cost_rs if np.isfinite(rs_gross) else np.nan
            r_net = (rs_net / unit_rs) if (np.isfinite(rs_net) and unit_rs > 0) else np.nan

            gk_comp = gk_base_compression(ltf_gk, lz.base_start_index, lz.base_end_index, lz.leg_start_index)
            dir_breadth_50 = b_sig["breadth_50dma"] if is_dem else (1.0 - b_sig["breadth_50dma"])

            rows.append({
                "combo": cu,
                "ticker": ticker,
                "sector": sec_folder or "UNKNOWN",
                "type": ztype,
                "is_demand": 1 if is_dem else 0,
                "is_hist_daily": bool(is_hist_daily),
                "htf_formed_at": m["htf_formed_at"],
                "ltf_formed_at": m["ltf_formed_at"],
                "entry_time": entry_time,
                "fill_time": rep["fill_time"],
                "exit_time_eff": rep["exit_time"],
                "entry_price": entry_price,
                "fill_price": rep["fill_price"],
                "stop": stop,
                "target": target,
                "rr_target": rr_use,
                "risk": risk,
                "risk_pct": risk_pct,
                "cost_in_r": cost_in_r,
                "cs_spread_20d": cs_spread_val,
                "eff_cost_in_r": max(0.0012, 0.0008 + cs_spread_val) / risk_pct,
                "gk_compression": gk_comp,
                "shares": shares,
                "unit_rs": unit_rs,
                "position_cost": pos_cost,
                "outcome": rep["outcome"],
                "decided_interval": rep["decided_interval"],
                "exit_detail": rep["detail"],
                "gap_fill": rep["gap_fill"],
                "r_gross": r_gross,
                "r_net": r_net,
                "rs_gross": rs_gross,
                "cost_rs": cost_rs,
                "rs_net": rs_net,
                "split_cross": split_hit,
                "ltf_strength": lz.strength,
                "ltf_base_count": lz.base_count,
                "ltf_base_to_leg": lz.base_to_leg,
                "htf_base_to_leg": hz.base_to_leg,
                "overlap_frac": m["overlap_frac_of_ltf"],
                "yz_coil_ratio": lz.yz_coil_ratio,
                "yz_impulse_z": lz.yz_impulse_z,
                "htf_yz_impulse_z": hz.yz_impulse_z,
                "osler_nudged": int(lz.osler_nudged),
                "zone_age_bars": m["zone_age_bars"],
                "trend_state": m["trend_state_at_entry"],
                "trend_aligned": 1 if ((is_dem and m["trend_state_at_entry"] == "up") or ((not is_dem) and m["trend_state_at_entry"] == "down")) else 0,
                "trend_vr4": vr4_val,
                "mkt_yz_vol_ratio": mkt_sig["yz_vol_ratio"],
                "mkt_tsmom": mkt_sig["tsmom"],
                "dir_mkt_tsmom": dir_mkt_tsmom,
                "dir_sector_rel_63": dir_sec_rel,
                "dir_stock_rs_63": dir_stock_rs_63,
                "breadth_50dma": b_sig["breadth_50dma"],
                "dir_breadth_50": dir_breadth_50,
                "barroso_vol_ratio": b_sig["barroso_vol_ratio"],
                "dm_crash_flag": b_sig["dm_crash_flag"],
                # Iter 6 Volume
                "rvol_20d": rvol_20d,
                "amihud_illiq_20d": amihud_20d,
                "base_vol_dryup": b_dry,
                "legout_rvol": l_rv,
                "vol_conviction": v_conv,
                # Iter 7 Behavioral Factors
                "dir_res_mom_126": f_sig["dir_res_mom_126"],
                "dir_res_mom_63": f_sig["dir_res_mom_63"],
                "fip_id_63": f_sig["fip_id_63"],
                "dir_fip_smooth": f_sig["dir_fip_smooth"],
                "dir_52w_anchor": f_sig["dir_52w_anchor"],
                "bns_jump_ratio_20": f_sig["bns_jump_ratio_20"],
                # Iter 8 India VIX VRP & Macro
                "india_vix": mac["india_vix"],
                "iv_rv_ratio": mac["iv_rv_ratio"],
                "vrp_z": mac["vrp_z"],
                "vix_term_stress": mac["vix_term_stress"],
                "fx_stress_21d": mac["fx_stress_21d"],
                "crude_shock_21d": mac["crude_shock_21d"],
                "spx_tsmom_21d": mac["spx_tsmom_21d"],
                "bank_nifty_rs_21d": mac["bank_nifty_rs_21d"],
                "macro_stress_score": mac["macro_stress_score"],
            })
    return rows


def _extended_indices_and_breadth(have: List[str], frames_dir: Path):
    """Load sector indices and breadth; stitch Yahoo ^NSEI/^NSEBANK past 2026-10-01 when running extended_2026q4."""
    indices = load_all_sector_indices(kite_cache_dir=KITE_CACHE_DIR)
    use_ext = (Path(frames_dir).name == Path(EXTENDED_FRAMES_DIR).name)
    if use_ext and "NIFTY50" in indices:
        y_nf = load_macro_series("NSEI")
        y_bk = load_macro_series("NSEBANK")
        cols = ["timestamp", "open", "high", "low", "close"]
        if not y_nf.empty:
            k_nf = indices["NIFTY50"]
            k_max = pd.to_datetime(k_nf["timestamp"]).max()
            add = y_nf[pd.to_datetime(y_nf["timestamp"]) > k_max][cols]
            if not add.empty:
                indices["NIFTY50"] = pd.concat([k_nf[cols], add], ignore_index=True).sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
        if not y_bk.empty and "NIFTYBANK" in indices:
            k_bk = indices["NIFTYBANK"]
            k_max = pd.to_datetime(k_bk["timestamp"]).max()
            add = y_bk[pd.to_datetime(y_bk["timestamp"]) > k_max][cols]
            if not add.empty:
                indices["NIFTYBANK"] = pd.concat([k_bk[cols], add], ignore_index=True).sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)

    regime_tables = build_all_regime_tables(indices)
    breadth_df, rs_panel = load_or_build_breadth(tickers=have, frames_dir=frames_dir)
    return regime_tables, breadth_df, rs_panel


def run_backtest_v2(
    spec: EngineV2Spec,
    combos: Tuple[str, ...] = ("DIT15", "WIT", "MIT", "W1D", "RMZ"),
    tickers: Optional[List[str]] = None,
    workers: int = 4,
) -> pd.DataFrame:
    """Run full-universe extended backtest across baseline + Iter 6-10 combos & features."""
    if tickers is None:
        tickers = load_universe()
    have = [
        t for t in tickers
        if has_frame(t, "1d", spec.frames_dir)
        and has_frame(t, "60m", spec.frames_dir)
        and has_frame(t, "15m", spec.frames_dir)
    ]

    regime_tables, breadth_df, rs_panel = _extended_indices_and_breadth(have, spec.frames_dir)
    rs_ex63 = rs_panel["ex63"]
    rs_ex21 = rs_panel["ex21"]
    sector_map = load_ticker_sector_map()
    vol_panels = build_volume_panels(have, force=False)
    factor_panels = build_factor_panels(have, force=False)
    macro_df = build_or_load_macro_regime(force=False)

    jobs = [(t, combos) for t in have]
    all_rows: List[dict] = []
    initargs = (spec, regime_tables, sector_map, breadth_df, rs_ex63, rs_ex21, vol_panels, factor_panels, macro_df)
    if workers <= 1:
        _init_v2_worker(*initargs)
        for job in jobs:
            all_rows.extend(_process_v2_ticker(job))
    else:
        with mp.Pool(workers, initializer=_init_v2_worker, initargs=initargs) as pool:
            for part in pool.imap_unordered(_process_v2_ticker, jobs, chunksize=8):
                all_rows.extend(part)

    if not all_rows:
        return pd.DataFrame()
    df = pd.DataFrame(all_rows)
    df["entry_time"] = pd.to_datetime(df["entry_time"])
    df["split"] = np.where(df["entry_time"] < pd.Timestamp("2026-01-01"), "train", "holdout")
    df["year"] = df["entry_time"].dt.year
    df = df.sort_values(["entry_time", "combo", "ticker"]).reset_index(drop=True)
    return df
