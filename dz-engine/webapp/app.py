"""Interactive Quant Studio & Desk Backend (10-Iteration Purged Research + Live Q4 2026 Scanner).

Serves on http://127.0.0.1:5055 using 100% local cached Parquet market data and
serialized frozen models in models/frozen_engine_v2/. Zero live Kite requests.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config as C  # noqa: E402
from api_v2 import LIVE_FRAMES_DIR, TRADES_DIR, api_v2, build_setup_insights  # noqa: E402
from backtest import EngineSpec, _combo_configs  # noqa: E402
from breadth import lookup_lagged_breadth, lookup_lagged_stock_rs  # noqa: E402
from data import load_raw_frame, load_ticker_sector_map, load_universe, build_frame  # noqa: E402
from factors import build_factor_panels, lookup_lagged_factors  # noqa: E402
from macro_regime import build_or_load_macro_regime, lookup_lagged_macro  # noqa: E402
from matching import build_trend_context, query_trend  # noqa: E402
from meta_model import predict_meta_decisions  # noqa: E402
from meta_model_v2 import predict_compact_rmz_meta  # noqa: E402
from microstructure import corwin_schultz_spread  # noqa: E402
from portfolio_v2 import PortfolioV2Config, simulate_portfolio_v2  # noqa: E402
from stats import simulate_portfolio  # noqa: E402
from strategies_v2 import _combo_v2_configs, _extended_indices_and_breadth  # noqa: E402
from trained_engine import FROZEN_DIR, rmz_engine_spec  # noqa: E402
from volume_micro import build_volume_panels, compute_zone_volume_conviction, lookup_lagged_volume  # noqa: E402
from zones import TREND_ZONE_CONFIG, detect_zones  # noqa: E402

app = Flask(__name__)
app.register_blueprint(api_v2)
FRONTEND_DIST = ROOT.parent / "old-webapp" / "frontend" / "dist"

_FROZEN_CACHE = None
_SCAN_CACHE: dict = {}


def _get_frozen_models():
    """Load serialized pre-2026 frozen Iter 10 models (Base3 + RMZ Venn-Abers)."""
    global _FROZEN_CACHE
    if _FROZEN_CACHE is None:
        art = joblib.load(FROZEN_DIR / "iter10_pre2026.joblib")
        _FROZEN_CACHE = (art["base3_model"], art["base3_cfg"], art["rmz_model"])
    return _FROZEN_CACHE


@app.route("/", defaults={"path": ""})
@app.route("/<path:path>")
def serve_frontend(path: str):
    if path.startswith("api/"):
        return jsonify({"error": "Not found"}), 404
    if FRONTEND_DIST.exists():
        if path:
            candidate = (FRONTEND_DIST / path).resolve()
            if candidate.is_file() and candidate.is_relative_to(FRONTEND_DIST.resolve()):
                return send_from_directory(FRONTEND_DIST, path)
        return send_from_directory(FRONTEND_DIST, "index.html")
    return jsonify({"error": "Frontend build missing. Run `npm run build` in old-webapp/frontend/."}), 503


@app.route("/api/scan", methods=["POST"])
def api_scan():
    body = request.get_json(silent=True) or {}
    combo = str(body.get("combo", "ALL")).upper()
    if combo not in ("ALL", "DIT15", "WIT", "MIT", "RMZ"):
        combo = "ALL"
    limit = min(80, max(5, int(body.get("limit", 40))))
    force = bool(body.get("force", False))

    cache_key = (combo, limit)
    if not force and cache_key in _SCAN_CACHE:
        return jsonify(_SCAN_CACHE[cache_key])

    tickers = load_universe()
    regime_tables, breadth_df, rs_panel = _extended_indices_and_breadth(tickers, LIVE_FRAMES_DIR)
    rs_ex63, rs_ex21 = rs_panel["ex63"], rs_panel["ex21"]
    sector_map = load_ticker_sector_map()
    nifty_reg = regime_tables.get("NIFTY50")
    vol_panels = build_volume_panels(tickers, force=False)
    factor_panels = build_factor_panels(tickers, force=False)
    macro_df = build_or_load_macro_regime(force=False)
    base3_model, base3_cfg, rmz_model = _get_frozen_models()

    base3_spec = EngineSpec(name="scan", compat_mode=False, strict_no_lookahead=True, pre_breakout_atr=True, split_guard=True, osler_cushion=True, dit15_min_strength=2, dit15_buffer_atr=0.2)
    rmz_spec = rmz_engine_spec(LIVE_FRAMES_DIR)
    combos_to_scan = ("DIT15", "WIT", "MIT", "RMZ") if combo == "ALL" else (combo,)

    b3_candidates: List[dict] = []
    rmz_candidates: List[dict] = []

    for c_name in combos_to_scan:
        if c_name == "RMZ":
            fspec, _, ltf_cfg = _combo_v2_configs("RMZ", rmz_spec)
        else:
            fspec, htf_cfg, ltf_cfg = _combo_configs(c_name, base3_spec)

        for t in tickers:
            ltf_df = build_frame(t, *fspec["ltf"], frames_dir=LIVE_FRAMES_DIR)
            if len(ltf_df) < 30:
                continue
            ltf_zones = detect_zones(ltf_df, config=ltf_cfg, allow_wick_to_wick=True)
            if not ltf_zones:
                continue

            last_close = float(ltf_df["close"].iloc[-1])
            last_low = float(ltf_df["low"].iloc[-1])
            last_high = float(ltf_df["high"].iloc[-1])
            last_ts = pd.Timestamp(ltf_df["timestamp"].iloc[-1])
            ed = last_ts.normalize()
            sec_folder = sector_map.get(t, "")
            sec_reg = regime_tables.get(sec_folder) if sec_folder else None

            # Strictly t-1 telemetry lookup
            df_1d = load_raw_frame(t, "1d", frames_dir=LIVE_FRAMES_DIR)
            cs_val = 0.002
            if len(df_1d) >= 22:
                cs_arr = corwin_schultz_spread(df_1d["high"].to_numpy(float), df_1d["low"].to_numpy(float), df_1d["close"].to_numpy(float), window=20)
                cs_val = float(cs_arr[-2]) if len(cs_arr) >= 2 else 0.002
            if cs_val > C.IT2_MAX_CS_SPREAD:
                continue

            b_sig = lookup_lagged_breadth(breadth_df, ed)
            ex63_v, _ = lookup_lagged_stock_rs(rs_ex63, rs_ex21, t, ed)
            mkt_pos = int(nifty_reg.index.searchsorted(ed, side="left")) - 1 if nifty_reg is not None else -1
            mkt_tsmom = float(nifty_reg["tsmom"].iloc[mkt_pos]) if mkt_pos >= 0 else 0.0
            mkt_vol_r = float(nifty_reg["yz_vol_ratio"].iloc[mkt_pos]) if mkt_pos >= 0 else 1.0
            mkt_r63 = float(nifty_reg["ret63"].iloc[mkt_pos]) if mkt_pos >= 0 else 0.0
            sec_rel = 0.0
            if sec_reg is not None and len(sec_reg) > 0:
                sp = int(sec_reg.index.searchsorted(ed, side="left")) - 1
                if sp >= 0 and pd.notna(sec_reg["ret63"].iloc[sp]):
                    sec_rel = float(sec_reg["ret63"].iloc[sp]) - mkt_r63
            rvol_20d, amihud_20d = lookup_lagged_volume(vol_panels, t, ed)
            mac = lookup_lagged_macro(macro_df, ed)
            vp = vol_panels.get(t)
            ltf_ts_arr = pd.to_datetime(ltf_df["timestamp"]).to_numpy()

            # Build trend context lazily per ticker+combo
            trend_df = build_frame(t, *fspec["trend"], frames_dir=LIVE_FRAMES_DIR)
            if len(trend_df) < 20:
                continue
            trend_zones = detect_zones(trend_df, config=TREND_ZONE_CONFIG, allow_wick_to_wick=False)
            trend_ctx = build_trend_context(trend_df, trend_zones, trend_tf=fspec["trend_tf"], strict_no_lookahead=True)
            t_state, vr4_val, _ = query_trend(trend_ctx, last_ts)

            if c_name != "RMZ":
                htf_df = build_frame(t, *fspec["htf"], frames_dir=LIVE_FRAMES_DIR)
                if len(htf_df) < 20:
                    continue
                htf_zones = detect_zones(htf_df, config=htf_cfg, allow_wick_to_wick=False)
                htf_ts_arr = pd.to_datetime(htf_df["timestamp"]).to_numpy()
                fresh_hz = [z for z in htf_zones if z.fresh]
                if not fresh_hz:
                    continue

            for lz in reversed(ltf_zones):
                if c_name == "DIT15" and lz.strength < 2:
                    continue
                if c_name == "RMZ" and lz.type != "demand":
                    continue
                if not lz.fresh:
                    tested_recent = lz.tested_at_timestamp is not None and pd.Timestamp(lz.tested_at_timestamp).normalize() >= (ed - pd.Timedelta(days=1))
                    if not tested_recent:
                        continue
                if lz.type == "demand" and t_state == "down":
                    continue
                if lz.type == "supply" and t_state == "up":
                    continue

                is_dem = lz.type == "demand"
                sign = 1.0 if is_dem else -1.0
                if sign * ex63_v < C.IT2_MIN_DIR_STOCK_RS:
                    continue
                risk = abs(lz.proximal_line - lz.distal_line)
                if risk <= 0 or lz.proximal_line <= 0:
                    continue
                cost_in_r = 0.0020 / (risk / lz.proximal_line)
                max_cr = rmz_spec.rmz_max_cost_r if c_name == "RMZ" else C.IT2_MAX_COST_IN_R
                if cost_in_r > max_cr:
                    continue

                dist_pct = ((lz.proximal_line - last_close) / last_close * 100.0) if is_dem else ((last_close - lz.proximal_line) / last_close * 100.0)
                tapped_now = (last_low <= lz.proximal_line <= last_high) or (
                    lz.tested_at_timestamp is not None and pd.Timestamp(lz.tested_at_timestamp).normalize() >= (ed - pd.Timedelta(days=1))
                )
                if tapped_now:
                    state_lbl = "Reacting"
                elif -1.0 <= (last_close - lz.proximal_line) / last_close * 100.0 * sign <= 4.5:
                    state_lbl = "Approaching"
                else:
                    continue

                if vp is not None:
                    b_dry, l_rv, v_conv = compute_zone_volume_conviction(
                        vp["dates"], vp["vol"], vp["rvol20"],
                        pd.Timestamp(ltf_ts_arr[lz.base_start_index]), pd.Timestamp(ltf_ts_arr[lz.base_end_index]),
                        pd.Timestamp(ltf_ts_arr[lz.leg_start_index]), pd.Timestamp(ltf_ts_arr[lz.leg_end_index]), ed,
                    )
                else:
                    b_dry, l_rv, v_conv = 1.0, 1.0, 0.0

                f_sig = lookup_lagged_factors(factor_panels, t, ed, is_demand=is_dem)
                if c_name == "RMZ":
                    if (
                        f_sig["dir_res_mom_126"] < C.IT7_RMZ_RES_MOM_MIN
                        or f_sig["dir_52w_anchor"] < C.IT7_RMZ_52W_MIN
                        or f_sig["fip_id_63"] > C.IT7_RMZ_FIP_MAX
                        or l_rv < C.IT7_RMZ_LEGOUT_RVOL_MIN
                        or f_sig["bns_jump_ratio_20"] > C.IT7_RMZ_BNS_MAX
                    ):
                        continue
                    matched_hz = lz
                    best_ov = 1.0
                    htf_formed_str = None
                    htf_base_start_str = None
                else:
                    l_lo, l_hi = min(lz.proximal_line, lz.distal_line), max(lz.proximal_line, lz.distal_line)
                    matched_hz, best_ov = None, 0.0
                    for hz in fresh_hz:
                        if hz.type != lz.type:
                            continue
                        h_lo, h_hi = min(hz.proximal_line, hz.distal_line), max(hz.proximal_line, hz.distal_line)
                        ov = (min(h_hi, l_hi) - max(h_lo, l_lo)) / max(1e-9, l_hi - l_lo)
                        if ov >= 0.30 and ov > best_ov:
                            matched_hz, best_ov = hz, ov
                    if matched_hz is None:
                        continue
                    htf_formed_str = pd.Timestamp(htf_ts_arr[matched_hz.leg_end_index]).strftime("%Y-%m-%d %H:%M")
                    htf_base_start_str = pd.Timestamp(htf_ts_arr[matched_hz.base_start_index]).strftime("%Y-%m-%d %H:%M")

                rr_use = float(fspec["rr"])
                if np.isfinite(vr4_val) and vr4_val >= 1.05 and sign * mkt_tsmom > 0.25:
                    rr_use += 0.5
                elif np.isfinite(vr4_val) and vr4_val < 0.85 and sign * mkt_tsmom < -0.15:
                    rr_use = max(1.5, rr_use - 0.25)
                if c_name == "RMZ" and C.IT8_VRP_ADAPTIVE_RR:
                    if mac["iv_rv_ratio"] >= 1.15 and sign * mkt_tsmom > 0.15 and mac["macro_stress_score"] < 0.75:
                        rr_use = min(4.0, rr_use + 0.35)
                    elif mac["macro_stress_score"] > 1.25:
                        rr_use = max(1.5, rr_use - 0.35)

                target = lz.proximal_line + rr_use * risk if is_dem else lz.proximal_line - rr_use * risk
                ltf_formed_str = pd.Timestamp(ltf_df["timestamp"].iloc[lz.leg_end_index]).strftime("%Y-%m-%d %H:%M")
                ltf_base_start_str = pd.Timestamp(ltf_df["timestamp"].iloc[lz.base_start_index]).strftime("%Y-%m-%d %H:%M")
                has_htf = c_name != "RMZ"
                rec = {
                    "combo": c_name, "ticker": t, "sector": sec_folder, "type": lz.type,
                    "is_demand": 1 if is_dem else 0, "state": state_lbl,
                    "last_close": round(last_close, 2), "entry_price": round(lz.proximal_line, 2),
                    "stop": round(lz.distal_line, 2), "target": round(target, 2),
                    "rr_target": round(rr_use, 2), "risk_pct": round(100.0 * risk / lz.proximal_line, 2),
                    "dist_pct": round(dist_pct, 2), "cost_in_r": round(cost_in_r, 3),
                    "cs_spread_20d": round(cs_val, 4),
                    "eff_cost_in_r": round(max(0.0012, 0.0008 + cs_val) / (risk / lz.proximal_line), 3),
                    "gk_compression": 1.0,
                    "yz_impulse_z": round(float(lz.yz_impulse_z), 2) if np.isfinite(lz.yz_impulse_z) else 1.5,
                    "yz_coil_ratio": round(float(lz.yz_coil_ratio), 2) if np.isfinite(lz.yz_coil_ratio) else 0.7,
                    "htf_yz_impulse_z": round(float(matched_hz.yz_impulse_z), 2) if np.isfinite(matched_hz.yz_impulse_z) else 1.5,
                    "htf_base_to_leg": round(float(matched_hz.base_to_leg), 2),
                    "ltf_base_to_leg": round(float(lz.base_to_leg), 2),
                    "ltf_base_count": int(lz.base_count),
                    "overlap_frac": round(best_ov, 2), "ltf_strength": int(lz.strength),
                    "zone_age_bars": int(len(ltf_df) - 1 - lz.leg_end_index),
                    "trend_state": t_state or "sideways",
                    "trend_aligned": 1 if ((is_dem and t_state == "up") or ((not is_dem) and t_state == "down")) else 0,
                    "trend_vr4": round(float(vr4_val), 2) if np.isfinite(vr4_val) else 1.0,
                    "mkt_yz_vol_ratio": mkt_vol_r, "barroso_vol_ratio": b_sig["barroso_vol_ratio"],
                    "dir_mkt_tsmom": sign * mkt_tsmom, "dir_sector_rel_63": sign * sec_rel,
                    "dir_stock_rs_63": round(sign * ex63_v, 3),
                    "dir_breadth_50": b_sig["breadth_50dma"] if is_dem else (1.0 - b_sig["breadth_50dma"]),
                    "dm_crash_flag": b_sig["dm_crash_flag"],
                    "rvol_20d": round(rvol_20d, 2), "amihud_illiq_20d": round(amihud_20d, 3),
                    "legout_rvol": round(l_rv, 2), "vol_conviction": round(v_conv, 3),
                    "dir_res_mom_126": round(f_sig["dir_res_mom_126"], 3),
                    "dir_52w_anchor": round(f_sig["dir_52w_anchor"], 3),
                    "bns_jump_ratio_20": round(f_sig["bns_jump_ratio_20"], 3),
                    "vrp_z": round(mac["vrp_z"], 3), "macro_stress_score": round(mac["macro_stress_score"], 3),
                    "rs_net": 0.0, "position_cost": 50000.0,
                    "formed_at": ltf_formed_str, "ltf_formed_at": ltf_formed_str, "htf_formed_at": htf_formed_str,
                    "ltf_base_start": ltf_base_start_str, "htf_base_start": htf_base_start_str,
                    "has_htf": has_htf,
                    "ltf_proximal": round(float(lz.proximal_line), 2), "ltf_distal": round(float(lz.distal_line), 2),
                    "htf_proximal": round(float(matched_hz.proximal_line), 2) if has_htf else None,
                    "htf_distal": round(float(matched_hz.distal_line), 2) if has_htf else None,
                    "as_of": last_ts.strftime("%Y-%m-%d %H:%M"),
                }
                if c_name == "RMZ":
                    rmz_candidates.append(rec)
                else:
                    b3_candidates.append(rec)
                break

    parts = []
    if b3_candidates:
        sb = predict_meta_decisions(base3_model, pd.DataFrame(b3_candidates), base3_cfg)
        sb["p_va"] = sb["p_hat"]
        sb["va_uncert"] = 0.0
        sb["va_p0"] = sb["p_hat"]
        sb["va_p1"] = sb["p_hat"]
        parts.append(sb)
    if rmz_candidates:
        sr = predict_compact_rmz_meta(rmz_model, pd.DataFrame(rmz_candidates))
        parts.append(sr)

    if parts:
        scored = pd.concat(parts, ignore_index=True)
        scored = scored.sort_values(["state", "exp_net_r"], ascending=[False, False]).head(limit).reset_index(drop=True)
        insights = build_setup_insights(scored, base3_model, rmz_model)
        keep_cols = [
            "combo", "ticker", "sector", "type", "state", "last_close", "entry_price",
            "stop", "target", "rr_target", "risk_pct", "dist_pct", "cost_in_r", "yz_impulse_z",
            "overlap_frac", "trend_state", "p_hat", "p_va", "va_uncert", "va_p0", "va_p1",
            "exp_net_r", "kelly_frac", "legout_rvol", "vol_conviction", "dir_res_mom_126",
            "dir_52w_anchor", "bns_jump_ratio_20", "vrp_z", "macro_stress_score",
            "formed_at", "ltf_formed_at", "htf_formed_at", "ltf_base_start", "htf_base_start",
            "has_htf", "ltf_proximal", "ltf_distal", "htf_proximal", "htf_distal", "as_of",
        ]
        out_rows = []
        for idx_s, (_, r) in enumerate(scored[keep_cols].iterrows()):
            d = {}
            for k, v in r.items():
                if v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v)):
                    d[k] = None
                elif isinstance(v, (bool, np.bool_)):
                    d[k] = bool(v)
                elif isinstance(v, (np.floating, float)):
                    d[k] = round(float(v), 3)
                elif isinstance(v, (np.integer, int)):
                    d[k] = int(v)
                else:
                    d[k] = v
            d["insight"] = insights[idx_s]
            out_rows.append(d)
    else:
        out_rows = []

    payload = {"combo": combo, "scanned": len(tickers), "count": len(out_rows), "setups": out_rows}
    _SCAN_CACHE[cache_key] = payload
    return jsonify(payload)


@app.route("/api/simulate", methods=["POST"])
def api_simulate():
    body = request.get_json(silent=True) or {}
    iter_id = str(body.get("iter_id", "iter10"))
    capital = float(body.get("capital", 300_000.0))
    risk_scale = float(body.get("risk_scale", 1.0))
    sec_cap = body.get("max_sector_concurrent", 2)
    sec_cap = int(sec_cap) if sec_cap not in (None, "", 0, "0") else None
    compounding = bool(body.get("compounding", iter_id == "iter10"))

    # Use uncompounded iter9_trades as the clean trade pool for iter10 so compounding never double-scales!
    csv_id = "iter9" if iter_id == "iter10" else iter_id
    path = TRADES_DIR / f"{csv_id}_trades.csv"
    if not path.exists():
        return jsonify({"error": f"Unknown iter_id {iter_id}"}), 400

    df = pd.read_csv(path, parse_dates=["entry_time", "fill_time", "exit_time_eff"])
    df = df[(df["year"] >= 2023) & df["outcome"].isin(["win", "loss"])].copy()

    if compounding:
        pcfg = PortfolioV2Config(
            initial_capital=capital,
            base_risk_pct=C.IT10_BASE_RISK_PCT * risk_scale,
            max_dd_budget=C.IT10_MAX_DD_BUDGET,
            min_surplus_mult=C.IT10_MIN_SURPLUS_MULT,
            use_compounding=True,
            use_sleeve_weights=C.IT10_USE_SLEEVE_WEIGHTS,
            max_sector_concurrent=sec_cap,
            max_single_pos_frac=C.IT10_MAX_SINGLE_POS_FRAC,
            n_trials=82,
        )
        res = simulate_portfolio_v2(df, cfg=pcfg, return_series=True)
    else:
        df["rs_net"] = df["rs_net"].astype(float) * risk_scale
        df["position_cost"] = df["position_cost"].astype(float) * risk_scale
        n_tr = {"iter0": 90, "iter0b": 4, "iter1": 8, "iter2": 14, "iter3": 19, "iter4": 24, "iter5": 40, "iter6": 46, "iter7": 55, "iter8": 64, "iter9": 74, "iter10": 82}.get(iter_id, 12)
        res = simulate_portfolio(df, initial_capital=capital, max_sector_concurrent=sec_cap, n_trials=n_tr, return_series=True)
    res.pop("trades", None)
    return jsonify({
        k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else v)
        for k, v in res.items()
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5055, debug=False, threaded=True)
