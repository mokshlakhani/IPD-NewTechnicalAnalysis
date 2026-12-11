"""Fast offline full-universe MTF backtester supporting baseline parity and upgraded research iterations."""
from __future__ import annotations

import multiprocessing as mp
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from breadth import (
    load_or_build_breadth,
    lookup_lagged_breadth,
    lookup_lagged_stock_rs,
)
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
from exits import replay_trade_offline
from matching import build_trend_context, match_zones
from microstructure import corwin_schultz_spread, garman_klass_vol, gk_base_compression
from volatility import build_all_regime_tables
from zones import (
    DEFAULT_CONFIG,
    LTF_ENTRY_CONFIG,
    MONTHLY_CONFIG,
    TREND_ZONE_CONFIG,
    WEEKLY_CONFIG,
    ZoneConfig,
    detect_zones,
    make_v2_config,
)

COST_ROUND_TRIP = 0.0020
BASE_RISK_RS = 1000.0
CAPITAL_PER_COMBO = 100_000.0


@dataclass
class EngineSpec:
    name: str
    entry_from: str = "2021-01-01"
    compat_mode: bool = True
    strict_no_lookahead: bool = False
    pre_breakout_atr: bool = False
    true_wick_half_body: bool = False
    osler_cushion: bool = False
    split_guard: bool = False
    dit15_min_strength: int = 2
    dit15_buffer_atr: float = 0.2
    dit15_strict_htf: bool = True
    dit15_htf_cap_ratio: Optional[float] = 0.6
    wit_htf_cap_ratio: Optional[float] = 0.6
    mit_rr: float = 3.0
    max_cost_in_r: Optional[float] = None
    max_eff_cost_in_r: Optional[float] = None
    max_cs_spread: Optional[float] = None
    min_dir_stock_rs: Optional[float] = None
    max_hold_days: Optional[Dict[str, Optional[int]]] = None
    gap_slippage_pct: float = 0.0
    be_trigger_r: float = 0.0
    be_lock_r: float = 0.0
    scale_out_r: float = 0.0
    scale_frac: float = 0.5
    regime_adaptive_rr: bool = False
    horizon_by_combo: Optional[Dict[str, int]] = None
    apply_trend_filter: bool = True
    frames_dir: Path = DEFAULT_FRAMES_DIR


def _combo_configs(combo: str, spec: EngineSpec) -> Tuple[dict, ZoneConfig, ZoneConfig]:
    """Return (frame_spec_dict, htf_cfg, ltf_cfg) for DIT15, WIT, or MIT."""
    c = combo.upper()
    if c == "DIT15":
        fspec = dict(
            htf=("daily", "1d", None, None),
            trend=("intraday", "60m", "2h", None),
            ltf=("intraday", "15m", None, None),
            trend_tf="2h",
            rr=2.0,
        )
        htf_cfg = make_v2_config(
            WEEKLY_CONFIG, "htf", "dit15",
            strict_htf=spec.dit15_strict_htf,
            legout_beyond_base_wick=True,
            htf_base_to_leg_cap=spec.dit15_htf_cap_ratio,
            compat_mode=spec.compat_mode,
            true_wick_half_body=spec.true_wick_half_body,
            pre_breakout_atr=spec.pre_breakout_atr,
            osler_cushion=False,
        )
        ltf_cfg = make_v2_config(
            LTF_ENTRY_CONFIG, "ltf", "dit15",
            distal_buffer_atr=spec.dit15_buffer_atr,
            compat_mode=spec.compat_mode,
            true_wick_half_body=spec.true_wick_half_body,
            pre_breakout_atr=spec.pre_breakout_atr,
            osler_cushion=spec.osler_cushion,
        )
        return fspec, htf_cfg, ltf_cfg

    if c == "WIT":
        fspec = dict(
            htf=("daily", "1d", "W", 400),
            trend=("daily", "1d", None, None),
            ltf=("intraday", "60m", "2h", None),
            trend_tf="1d",
            rr=2.0,
        )
        htf_cfg = make_v2_config(
            WEEKLY_CONFIG, "htf", "wit",
            strict_htf=False,
            legout_beyond_base_wick=False,
            htf_base_to_leg_cap=spec.wit_htf_cap_ratio,
            compat_mode=spec.compat_mode,
            true_wick_half_body=spec.true_wick_half_body,
            pre_breakout_atr=spec.pre_breakout_atr,
            osler_cushion=False,
        )
        ltf_cfg = make_v2_config(
            LTF_ENTRY_CONFIG, "ltf", "wit",
            distal_buffer_atr=0.1,
            compat_mode=spec.compat_mode,
            true_wick_half_body=spec.true_wick_half_body,
            pre_breakout_atr=spec.pre_breakout_atr,
            osler_cushion=spec.osler_cushion,
        )
        return fspec, htf_cfg, ltf_cfg

    if c == "MIT":
        fspec = dict(
            htf=("daily", "1d", "ME", None),
            trend=("daily", "1d", "W", 400),
            ltf=("daily", "1d", None, None),
            trend_tf="W",
            rr=spec.mit_rr,
        )
        htf_cfg = make_v2_config(
            MONTHLY_CONFIG, "htf", "mit",
            strict_htf=False,
            legout_beyond_base_wick=True,
            htf_base_to_leg_cap=None,
            compat_mode=spec.compat_mode,
            true_wick_half_body=spec.true_wick_half_body,
            pre_breakout_atr=spec.pre_breakout_atr,
            osler_cushion=False,
        )
        ltf_cfg = make_v2_config(
            LTF_ENTRY_CONFIG, "ltf", "mit",
            distal_buffer_atr=0.1,
            compat_mode=spec.compat_mode,
            true_wick_half_body=spec.true_wick_half_body,
            pre_breakout_atr=spec.pre_breakout_atr,
            osler_cushion=spec.osler_cushion,
        )
        return fspec, htf_cfg, ltf_cfg

    raise ValueError(f"Unknown combo: {combo}")


def scan_start_for_combo(combo: str, entry_time: pd.Timestamp) -> pd.Timestamp:
    c = combo.upper()
    day = entry_time.normalize()
    if c == "DIT15":
        return entry_time
    if c == "MIT":
        return day + pd.Timedelta(hours=9, minutes=15)
    for k in range(7):
        s = day + pd.Timedelta(hours=9, minutes=15) + pd.Timedelta(hours=k)
        if s >= entry_time:
            return s
    return day + pd.Timedelta(days=1, hours=9, minutes=15)


_WORKER_STATE: dict = {}


def _init_worker(spec: EngineSpec, regime_tables: dict, sector_map: dict, breadth_df, rs_ex63, rs_ex21):
    _WORKER_STATE["spec"] = spec
    _WORKER_STATE["regime"] = regime_tables
    _WORKER_STATE["sector_map"] = sector_map
    _WORKER_STATE["breadth"] = breadth_df
    _WORKER_STATE["rs_ex63"] = rs_ex63
    _WORKER_STATE["rs_ex21"] = rs_ex21


def _lookup_lagged_regime(reg_df: Optional[pd.DataFrame], entry_day: pd.Timestamp) -> dict:
    """Strictly t-1 lookup: last daily index bar strictly BEFORE entry_day."""
    if reg_df is None or reg_df.empty:
        return dict(yz_vol_ratio=1.0, tsmom=0.0, ret63=0.0, above200=np.nan, vr4=np.nan)
    pos = int(reg_df.index.searchsorted(entry_day, side="left")) - 1
    if pos < 0:
        return dict(yz_vol_ratio=1.0, tsmom=0.0, ret63=0.0, above200=np.nan, vr4=np.nan)
    row = reg_df.iloc[pos]
    return dict(
        yz_vol_ratio=float(row["yz_vol_ratio"]) if pd.notna(row["yz_vol_ratio"]) else 1.0,
        tsmom=float(row["tsmom"]) if pd.notna(row["tsmom"]) else 0.0,
        ret63=float(row["ret63"]) if pd.notna(row["ret63"]) else 0.0,
        above200=float(row["above200"]) if pd.notna(row["above200"]) else np.nan,
        vr4=float(row["vr4"]) if pd.notna(row["vr4"]) else np.nan,
    )


def _process_ticker_job(args: Tuple[str, Tuple[str, ...]]) -> List[dict]:
    ticker, combos = args
    spec: EngineSpec = _WORKER_STATE["spec"]
    regime_tables: dict = _WORKER_STATE["regime"]
    sector_map: dict = _WORKER_STATE["sector_map"]
    breadth_df = _WORKER_STATE["breadth"]
    rs_ex63 = _WORKER_STATE["rs_ex63"]
    rs_ex21 = _WORKER_STATE["rs_ex21"]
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
    else:
        d1_ts = np.array([], dtype="datetime64[ns]")
        d1_cs = np.array([], dtype=float)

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

    entry_from_ts = pd.Timestamp(spec.entry_from)
    sec_folder = sector_map.get(ticker, "")
    nifty_reg = regime_tables.get("NIFTY50")
    sec_reg = regime_tables.get(sec_folder) if sec_folder else None

    rows: List[dict] = []
    for combo in combos:
        fspec, htf_cfg, ltf_cfg = _combo_configs(combo, spec)
        htf_df = build_frame(ticker, *fspec["htf"], frames_dir=fdir)
        ltf_df = build_frame(ticker, *fspec["ltf"], frames_dir=fdir)
        if len(htf_df) < 20 or len(ltf_df) < 20:
            continue

        htf_zones = detect_zones(htf_df, config=htf_cfg, allow_wick_to_wick=False)
        if not htf_zones:
            continue

        trend_ctx = None
        if spec.apply_trend_filter:
            trend_df = build_frame(ticker, *fspec["trend"], frames_dir=fdir)
            if len(trend_df) < 20:
                continue
            trend_zones = detect_zones(trend_df, config=TREND_ZONE_CONFIG, allow_wick_to_wick=False)
            trend_ctx = build_trend_context(
                trend_df, trend_zones,
                trend_tf=fspec["trend_tf"],
                strict_no_lookahead=spec.strict_no_lookahead,
            )

        ltf_zones = detect_zones(ltf_df, config=ltf_cfg, allow_wick_to_wick=True)
        if not ltf_zones:
            continue

        matches = match_zones(
            htf_zones, htf_df, ltf_zones, ltf_df,
            trend_ctx=trend_ctx,
            apply_trend_filter=spec.apply_trend_filter,
        )

        ltf_ts_arr = pd.to_datetime(ltf_df["timestamp"]).to_numpy()
        ltf_gk = garman_klass_vol(
            ltf_df["open"].to_numpy(dtype=float),
            ltf_df["high"].to_numpy(dtype=float),
            ltf_df["low"].to_numpy(dtype=float),
            ltf_df["close"].to_numpy(dtype=float),
        )
        rr = float(fspec["rr"])
        horizon_days = (spec.horizon_by_combo or {}).get(combo.upper(), 90)
        max_hold = (spec.max_hold_days or {}).get(combo.upper())

        for m in matches:
            e_idx = m["ltf_tested_at_index"]
            if e_idx is None:
                continue
            entry_time = pd.Timestamp(ltf_ts_arr[e_idx])
            if entry_time < entry_from_ts:
                continue

            lz = m["ltf_zone"]
            hz = m["htf_zone"]
            if combo.upper() == "DIT15" and lz.strength < spec.dit15_min_strength:
                continue

            entry_price = float(m["ltf_proximal"])
            stop = float(m["ltf_distal"])
            risk = abs(entry_price - stop)
            if risk <= 0 or entry_price <= 0:
                continue

            risk_pct = risk / entry_price
            cost_in_r = COST_ROUND_TRIP / risk_pct
            if spec.max_cost_in_r is not None and cost_in_r > spec.max_cost_in_r:
                continue

            ed = entry_time.normalize()
            ed_np = np.datetime64(ed)
            cs_pos = int(np.searchsorted(d1_ts, ed_np, side="left")) - 1 if len(d1_ts) > 0 else -1
            cs_spread_val = float(d1_cs[cs_pos]) if cs_pos >= 0 else 0.002
            eff_cost_pct = max(0.0012, 0.0008 + cs_spread_val)
            eff_cost_in_r = eff_cost_pct / risk_pct
            if spec.max_cs_spread is not None and cs_spread_val > spec.max_cs_spread:
                continue
            if spec.max_eff_cost_in_r is not None and eff_cost_in_r > spec.max_eff_cost_in_r:
                continue

            mkt_sig = _lookup_lagged_regime(nifty_reg, ed)
            sec_sig = _lookup_lagged_regime(sec_reg, ed) if sec_reg is not None else None
            b_sig = lookup_lagged_breadth(breadth_df, ed)
            ex63_val, ex21_val = lookup_lagged_stock_rs(rs_ex63, rs_ex21, ticker, ed)
            ztype = m["type"]
            sign = 1.0 if ztype == "demand" else -1.0
            dir_stock_rs_63 = sign * ex63_val
            dir_stock_rs_21 = sign * ex21_val
            if spec.min_dir_stock_rs is not None and dir_stock_rs_63 < spec.min_dir_stock_rs:
                continue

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

            target = entry_price + rr_use * risk if ztype == "demand" else entry_price - rr_use * risk
            s_start = scan_start_for_combo(combo, entry_time)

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

            rep = replay_trade_offline(
                arrays_15m, arrays_1m, ztype, entry_price, stop, target, s_start,
                horizon_days=horizon_days, max_hold_days=max_hold,
                gap_slippage_pct=spec.gap_slippage_pct,
                be_trigger_r=spec.be_trigger_r, be_lock_r=spec.be_lock_r,
                scale_out_r=spec.scale_out_r, scale_frac=spec.scale_frac,
            )

            split_hit = crosses_split(
                split_dates,
                m["htf_base_start_at"],
                rep["exit_time"] if rep["exit_time"] is not None else entry_time,
            )
            if spec.split_guard and split_hit:
                continue

            r_gross = float(rep["r"]) if rep["r"] is not None else np.nan
            unit_rs = shares * risk
            pos_cost = shares * entry_price
            rs_gross = r_gross * unit_rs if np.isfinite(r_gross) else np.nan
            cost_rs = COST_ROUND_TRIP * pos_cost
            rs_net = rs_gross - cost_rs if np.isfinite(rs_gross) else np.nan
            r_net = (rs_net / unit_rs) if (np.isfinite(rs_net) and unit_rs > 0) else np.nan
            rs_net_eff = (rs_gross - eff_cost_pct * pos_cost) if np.isfinite(rs_gross) else np.nan
            r_net_eff = (rs_net_eff / unit_rs) if (np.isfinite(rs_net_eff) and unit_rs > 0) else np.nan

            gk_comp = gk_base_compression(ltf_gk, lz.base_start_index, lz.base_end_index, lz.leg_start_index)
            dir_breadth_50 = b_sig["breadth_50dma"] if ztype == "demand" else (1.0 - b_sig["breadth_50dma"])

            rows.append({
                "combo": combo.upper(),
                "ticker": ticker,
                "sector": sec_folder or "UNKNOWN",
                "type": ztype,
                "is_demand": 1 if ztype == "demand" else 0,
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
                "eff_cost_in_r": eff_cost_in_r,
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
                "r_net_eff": r_net_eff,
                "rs_gross": rs_gross,
                "cost_rs": cost_rs,
                "rs_net": rs_net,
                "rs_net_eff": rs_net_eff,
                "split_cross": split_hit,
                # Microstructure & zone features (all known at entry_time)
                "ltf_strength": lz.strength,
                "ltf_exciting": lz.exciting_candles,
                "ltf_has_gap": int(lz.has_gap),
                "ltf_base_count": lz.base_count,
                "ltf_base_to_leg": lz.base_to_leg,
                "htf_base_count": hz.base_count,
                "htf_base_to_leg": hz.base_to_leg,
                "overlap_frac": m["overlap_frac_of_ltf"],
                "yz_coil_ratio": lz.yz_coil_ratio,
                "yz_impulse_z": lz.yz_impulse_z,
                "htf_yz_impulse_z": hz.yz_impulse_z,
                "osler_dist_atr": lz.osler_dist_atr,
                "osler_nudged": int(lz.osler_nudged),
                "zone_age_bars": m["zone_age_bars"],
                "trend_state": m["trend_state_at_entry"],
                "trend_aligned": 1 if ((ztype == "demand" and m["trend_state_at_entry"] == "up") or (ztype == "supply" and m["trend_state_at_entry"] == "down")) else 0,
                "trend_vr4": vr4_val,
                "trend_er": m["trend_er"],
                "mkt_yz_vol_ratio": mkt_sig["yz_vol_ratio"],
                "mkt_tsmom": mkt_sig["tsmom"],
                "dir_mkt_tsmom": dir_mkt_tsmom,
                "dir_sector_rel_63": dir_sec_rel,
                "dir_stock_rs_63": dir_stock_rs_63,
                "dir_stock_rs_21": dir_stock_rs_21,
                "mkt_above200": mkt_sig["above200"],
                "breadth_50dma": b_sig["breadth_50dma"],
                "dir_breadth_50": dir_breadth_50,
                "breadth_20d_hl": b_sig["breadth_20d_hl"],
                "cs_dispersion_20d": b_sig["cs_dispersion_20d"],
                "barroso_vol_126": b_sig["barroso_vol_126"],
                "barroso_vol_ratio": b_sig["barroso_vol_ratio"],
                "dm_crash_flag": b_sig["dm_crash_flag"],
            })
    return rows


def run_backtest(
    spec: EngineSpec,
    combos: Tuple[str, ...] = ("DIT15", "WIT", "MIT"),
    tickers: Optional[List[str]] = None,
    workers: int = 4,
) -> pd.DataFrame:
    """Run full-universe offline backtest across combos and return resolved + raw trade DataFrame."""
    if tickers is None:
        tickers = load_universe()
    have = [
        t for t in tickers
        if has_frame(t, "1d", spec.frames_dir)
        and has_frame(t, "60m", spec.frames_dir)
        and has_frame(t, "15m", spec.frames_dir)
    ]
    indices = load_all_sector_indices(kite_cache_dir=KITE_CACHE_DIR)
    regime_tables = build_all_regime_tables(indices)
    sector_map = load_ticker_sector_map()
    breadth_df, rs_panel = load_or_build_breadth(tickers=have, frames_dir=spec.frames_dir)
    rs_ex63 = rs_panel["ex63"]
    rs_ex21 = rs_panel["ex21"]

    jobs = [(t, combos) for t in have]
    all_rows: List[dict] = []
    if workers <= 1:
        _init_worker(spec, regime_tables, sector_map, breadth_df, rs_ex63, rs_ex21)
        for job in jobs:
            all_rows.extend(_process_ticker_job(job))
    else:
        with mp.Pool(workers, initializer=_init_worker, initargs=(spec, regime_tables, sector_map, breadth_df, rs_ex63, rs_ex21)) as pool:
            for part in pool.imap_unordered(_process_ticker_job, jobs, chunksize=8):
                all_rows.extend(part)

    if not all_rows:
        return pd.DataFrame()
    df = pd.DataFrame(all_rows)
    df["entry_time"] = pd.to_datetime(df["entry_time"])
    df["split"] = np.where(df["entry_time"] < pd.Timestamp("2026-01-01"), "train", "holdout")
    df["year"] = df["entry_time"].dt.year
    df = df.sort_values(["entry_time", "combo", "ticker"]).reset_index(drop=True)
    return df
