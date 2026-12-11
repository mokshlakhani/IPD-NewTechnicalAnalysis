"""Master 10-Iteration Quant Research Benchmark, Model Freezer & Dashboard Builder (2021-2026).

Generates:
  - dz-engine/results/iterations_v3/ITERATION_REPORT_V3.md
  - dz-engine/results/iterations_v3/dashboard_data.json
  - dz-engine/results/iterations_v3/iter{0..10}_trades.csv
  - dz-engine/models/frozen_engine_v2/{manifest.json, iter5_pre*.joblib, iter10_pre*.joblib}
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import config as C  # noqa: E402
from backtest import EngineSpec, run_backtest  # noqa: E402
from breadth import load_or_build_breadth  # noqa: E402
from data import DEFAULT_FRAMES_DIR, ensure_parquet_cache  # noqa: E402
from external_data import EXTENDED_FRAMES_DIR  # noqa: E402
from meta_model import (  # noqa: E402
    META_FEATURES,
    MetaConfig,
    fit_meta_model,
    predict_meta_decisions,
    purged_train_indices,
    run_purged_walk_forward,
)
from meta_model_v2 import (  # noqa: E402
    apply_iter6_vol_tilt,
    apply_iter8_macro_tilt,
    fit_compact_rmz_meta,
    predict_compact_rmz_meta,
    run_compact_rmz_wf,
)
from portfolio import apply_iteration4_risk_budget  # noqa: E402
from portfolio_v2 import PortfolioV2Config, simulate_portfolio_v2  # noqa: E402
from stats import block_bootstrap_ci, paired_block_diff_ci, simulate_portfolio  # noqa: E402
from strategies_v2 import run_backtest_v2  # noqa: E402
from trained_engine import (  # noqa: E402
    base3_engine_spec,
    execute_frozen_engine,
    rmz_engine_spec,
    train_and_freeze_models,
)

OUT_DIR = ROOT / "results" / "iterations_v3"


def summarize(
    df: pd.DataFrame,
    label: str,
    n_trials: int = 1,
    max_sec: int | None = 2,
    return_series: bool = False,
    port_v2_cfg: PortfolioV2Config | None = None,
) -> dict:
    sub = df[df["outcome"].isin(["win", "loss"])].copy()
    if sub.empty:
        return dict(
            label=label, n=0, taken=0, win_pct=0.0, ci="n/a", ci_lo=0.0, ci_hi=0.0,
            gross_r=0.0, net_r=0.0, net_rs=0.0, total_ret_pct=0.0, cagr_pct=0.0,
            sharpe=0.0, sortino=0.0, max_dd=0.0, calmar=0.0, pf=0.0, dsr=0.5,
        )
    w_pct = 100.0 * float((sub["outcome"] == "win").mean())
    lo, hi = block_bootstrap_ci(sub, "win_rate")
    if port_v2_cfg is not None:
        port = simulate_portfolio_v2(sub, cfg=port_v2_cfg, return_series=return_series)
    else:
        port = simulate_portfolio(sub, initial_capital=300_000.0, max_sector_concurrent=max_sec, n_trials=n_trials, return_series=return_series)
    out = dict(
        label=label,
        n=len(sub),
        taken=int(port["taken"]),
        win_pct=round(w_pct, 2),
        ci=f"[{lo:.0f}-{hi:.0f}]",
        ci_lo=round(float(lo), 1),
        ci_hi=round(float(hi), 1),
        gross_r=round(float(sub["r_gross"].mean()), 4),
        net_r=round(float(sub["r_net"].mean()), 4),
        net_rs=round(float(port["net_pnl"]), 2),
        total_ret_pct=round(float(port["total_return_pct"]), 2),
        cagr_pct=round(float(port["cagr_pct"]), 2),
        sharpe=round(float(port["sharpe"]), 3),
        sortino=round(float(port["sortino"]), 3),
        max_dd=round(float(port["max_dd_pct"]), 2),
        calmar=round(float(port["calmar"]), 3),
        pf=round(float(port["profit_factor"]), 3),
        dsr=round(float(port["dsr_prob"]), 4),
    )
    if return_series:
        out["dates"] = port["dates"]
        out["equity_curve"] = port["equity_curve"]
        out["drawdown_curve"] = port["drawdown_curve"]
    return out


def md_row(m: dict) -> str:
    if m["n"] == 0:
        return f"| {m['label']} | 0 | - | - | - | - | - | - | - | - | - |"
    return (
        f"| {m['label']} | {m['n']} | {m['win_pct']:.1f}% {m['ci']} | {m['gross_r']:+.3f} | "
        f"{m['net_r']:+.3f} | {m['net_rs']:+,.0f} | {m['sharpe']:.2f} | {m['max_dd']:.1f}% | "
        f"{m['calmar']:.2f} | {m['pf']:.2f} | {m['dsr']:.3f} |"
    )


def _dedup_rmz(df_b: pd.DataFrame, df_r: pd.DataFrame) -> pd.DataFrame:
    if df_b.empty or df_r.empty:
        return df_r
    mit = df_b[df_b["combo"] == "MIT"]
    keys = set(zip(mit["ticker"], pd.to_datetime(mit["entry_time"]).dt.normalize(), mit["type"]))
    r_keys = list(zip(df_r["ticker"], pd.to_datetime(df_r["entry_time"]).dt.normalize(), df_r["type"]))
    return df_r[[k not in keys for k in r_keys]].copy()


def _serialize_trades(df_t: pd.DataFrame) -> list:
    s = df_t[df_t["outcome"].isin(["win", "loss"])].copy()
    cols = [
        "combo", "ticker", "sector", "type", "entry_time", "fill_time", "exit_time_eff",
        "entry_price", "stop", "target", "rr_target", "risk", "risk_pct", "cost_in_r",
        "cs_spread_20d", "outcome", "r_gross", "r_net", "rs_net", "position_cost",
        "yz_impulse_z", "yz_coil_ratio", "gk_compression", "overlap_frac", "ltf_strength",
        "trend_state", "trend_vr4", "dir_mkt_tsmom", "dir_stock_rs_63", "osler_nudged",
        "breadth_50dma", "barroso_vol_ratio", "dm_crash_flag",
    ]
    for extra in (
        "p_hat", "p_va", "exp_net_r", "kelly_frac", "risk_mult",
        "legout_rvol", "vol_conviction", "dir_res_mom_126", "dir_52w_anchor", "bns_jump_ratio_20",
        "vrp_z", "macro_stress_score",
    ):
        if extra in s.columns:
            cols.append(extra)
    recs = []
    for _, row in s.sort_values("entry_time", ascending=False).iterrows():
        d = {}
        for col in cols:
            v = row.get(col)
            if pd.isna(v):
                d[col] = None
            elif isinstance(v, pd.Timestamp):
                d[col] = v.strftime("%Y-%m-%d %H:%M")
            elif isinstance(v, (np.integer, int)):
                d[col] = int(v)
            elif isinstance(v, (np.floating, float)):
                d[col] = round(float(v), 4)
            else:
                d[col] = str(v)
        recs.append(d)
    return recs


def main():
    t_start = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_parquet_cache()
    breadth_df, _ = load_or_build_breadth(frames_dir=DEFAULT_FRAMES_DIR)

    lines = []
    P = lambda s="": (lines.append(s), print(s))  # noqa: E731

    P("# 10-Iteration Quantitative Research & Engineering Overhaul Report")
    P("Universe: 503 NSE stocks (Kite Parquet + Numba JIT + Yahoo Finance OHLCV/Volume/India VIX/Global Macro), 2021–2026, `0.20%` round-trip costs, Rs 3,00,000 pooled capital.")
    P("Validation discipline: Iterations 6–10 engineered and gated strictly on Purged & Embargoed Walk-Forward CV (`2023–2025`, `< 2026-01-01`). `2026-01-01..2026-10-01` Holdout and `2026-10-02..2026-12-11` Q4 Live Unseen windows evaluated once after freezing.\n")

    # ---- Iterations 0-5 (Base3 reproducible parity) ----
    t = time.perf_counter()
    df0 = run_backtest(EngineSpec(name="Iter0_BaselineV6", compat_mode=True, strict_no_lookahead=False, dit15_min_strength=2, dit15_buffer_atr=0.2), workers=4)
    dt0 = time.perf_counter() - t

    t = time.perf_counter()
    df0b = run_backtest(EngineSpec(name="Iter0b_CleanMath", compat_mode=False, strict_no_lookahead=True, pre_breakout_atr=True, true_wick_half_body=False, split_guard=True, gap_slippage_pct=C.GAP_SLIPPAGE_PCT, dit15_min_strength=2, dit15_buffer_atr=0.2), workers=4)
    dt0b = time.perf_counter() - t

    t = time.perf_counter()
    df1 = run_backtest(EngineSpec(name="Iter1_OslerCostFloor", compat_mode=False, strict_no_lookahead=True, pre_breakout_atr=True, true_wick_half_body=False, split_guard=True, gap_slippage_pct=C.GAP_SLIPPAGE_PCT, osler_cushion=True, max_cost_in_r=C.IT2_MAX_COST_IN_R, dit15_min_strength=2, dit15_buffer_atr=0.2), workers=4)
    dt1 = time.perf_counter() - t

    t = time.perf_counter()
    df2 = run_backtest(EngineSpec(name="Iter2_CorwinSchultz_RS", compat_mode=False, strict_no_lookahead=True, pre_breakout_atr=True, true_wick_half_body=False, split_guard=True, gap_slippage_pct=C.GAP_SLIPPAGE_PCT, osler_cushion=True, max_cost_in_r=C.IT2_MAX_COST_IN_R, max_cs_spread=C.IT2_MAX_CS_SPREAD, min_dir_stock_rs=C.IT2_MIN_DIR_STOCK_RS, dit15_min_strength=2, dit15_buffer_atr=0.2), workers=4)
    dt2 = time.perf_counter() - t

    t = time.perf_counter()
    df3_raw = run_backtest_v2(base3_engine_spec(DEFAULT_FRAMES_DIR), combos=("DIT15", "WIT", "MIT"), workers=4)
    dt3 = time.perf_counter() - t

    t = time.perf_counter()
    df4 = apply_iteration4_risk_budget(df3_raw, use_barroso=C.IT4_USE_BARROSO_VOL, use_dm_breadth=C.IT4_USE_DM_BREADTH)
    dt4 = dt3 + (time.perf_counter() - t)

    t = time.perf_counter()
    df4_res = df4[df4["outcome"].isin(["win", "loss"])].sort_values("entry_time").reset_index(drop=True)
    mcfg5 = MetaConfig(c_reg=C.META_C_REG, shrinkage=C.META_SHRINKAGE, edge_min=C.META_EDGE_MIN, rank_min=C.META_RANK_MIN, kelly_mult=C.META_KELLY_MULT, vol_managed=True, embargo_days=C.META_EMBARGO_DAYS, use_uniqueness_weights=C.META_USE_UNIQUENESS, use_ensemble=C.META_USE_ENSEMBLE)
    df5_wf = run_purged_walk_forward(df4_res[df4_res["split"] == "train"], mcfg5, val_years=(2023, 2024, 2025))
    tr_26_b, ho_26_b = purged_train_indices(df4_res, pd.Timestamp("2026-01-01"), pd.Timestamp("2027-01-01"), embargo_days=mcfg5.embargo_days)
    m5_26 = fit_meta_model(df4_res.iloc[tr_26_b], mcfg5)
    df5_ho = predict_meta_decisions(m5_26, df4_res.iloc[ho_26_b], mcfg5)
    df5_ho["wf_fold_year"] = 2026
    df5_all = pd.concat([df5_wf, df5_ho], ignore_index=True)
    df5_kept = df5_all[df5_all["meta_keep"]].copy()
    dt5 = dt4 + (time.perf_counter() - t)

    # ---- Iter 6: Volume Conviction Tilt on Base3 ----
    t = time.perf_counter()
    df6 = apply_iter6_vol_tilt(df5_kept)
    dt6 = dt5 + (time.perf_counter() - t)

    # ---- Iter 7: + RMZ Static 2.0R Institutional Pullback Sleeve ----
    t = time.perf_counter()
    sp_r7 = rmz_engine_spec(DEFAULT_FRAMES_DIR)
    sp_r7.rmz_rr = 2.0
    sp_r7.vrp_adaptive_rr = False
    sp_r7.macro_defensive_rr = False
    sp_r7.scale_out_r = 0.0
    df_r7_raw = run_backtest_v2(sp_r7, combos=("RMZ",), workers=4)
    df_r7_res = apply_iter6_vol_tilt(apply_iteration4_risk_budget(df_r7_raw[df_r7_raw["outcome"].isin(["win", "loss"])].copy()))
    df_r7_res = _dedup_rmz(df6, df_r7_res)
    df7 = pd.concat([df6, df_r7_res], ignore_index=True).sort_values("entry_time").reset_index(drop=True)
    dt7 = dt6 + (time.perf_counter() - t)

    # ---- Iter 8: + India VIX VRP Adaptive Targets + Partial Scale-Out + Macro Stress Tilt ----
    t = time.perf_counter()
    df_r8_raw = run_backtest_v2(rmz_engine_spec(DEFAULT_FRAMES_DIR), combos=("RMZ",), workers=4)
    df_r8_res = apply_iter8_macro_tilt(apply_iter6_vol_tilt(apply_iteration4_risk_budget(df_r8_raw[df_r8_raw["outcome"].isin(["win", "loss"])].copy())))
    df_r8_res = _dedup_rmz(df6, df_r8_res)
    df6_m = apply_iter8_macro_tilt(df6)
    df8 = pd.concat([df6_m, df_r8_res], ignore_index=True).sort_values("entry_time").reset_index(drop=True)
    dt8 = dt7 + (time.perf_counter() - t)

    # ---- Iter 9: + Purged OOF Inductive Venn-Abers Calibrated Dual-Sleeve Meta-Labeler ----
    t = time.perf_counter()
    df_r8_sorted = df_r8_res.sort_values("entry_time").reset_index(drop=True)
    df9_wf = run_compact_rmz_wf(df_r8_sorted[df_r8_sorted["split"] == "train"], c_reg=C.IT9_VA_C_REG, lam=C.IT9_VA_UNCERT_LAMBDA, keep_q=C.IT9_VA_KEEP_QUANTILE, kelly_amp=C.IT9_VA_KELLY_AMP, val_years=(2023, 2024, 2025), embargo_days=C.META_EMBARGO_DAYS)
    tr_26_r, ho_26_r = purged_train_indices(df_r8_sorted, pd.Timestamp("2026-01-01"), pd.Timestamp("2027-01-01"), embargo_days=C.META_EMBARGO_DAYS)
    m9_26 = fit_compact_rmz_meta(df_r8_sorted.iloc[tr_26_r], c_reg=C.IT9_VA_C_REG, lam=C.IT9_VA_UNCERT_LAMBDA, keep_q=C.IT9_VA_KEEP_QUANTILE, kelly_amp=C.IT9_VA_KELLY_AMP, embargo_days=C.META_EMBARGO_DAYS)
    df9_ho = predict_compact_rmz_meta(m9_26, df_r8_sorted.iloc[ho_26_r])
    df9_ho["wf_fold_year"] = 2026
    df9_all_r = pd.concat([df9_wf, df9_ho], ignore_index=True)
    df9_kept_r = df9_all_r[df9_all_r["meta_keep"]].copy()
    df9 = pd.concat([df6_m, df9_kept_r], ignore_index=True).sort_values("entry_time").reset_index(drop=True)
    dt9 = dt8 + (time.perf_counter() - t)

    # ---- Iter 10: + Grossman-Zhou Drawdown-Constrained Equity Compounding ----
    t = time.perf_counter()
    df10 = df9.copy()
    port10_cfg = PortfolioV2Config(
        initial_capital=300_000.0,
        base_risk_pct=C.IT10_BASE_RISK_PCT,
        max_dd_budget=C.IT10_MAX_DD_BUDGET,
        min_surplus_mult=C.IT10_MIN_SURPLUS_MULT,
        use_compounding=True,
        use_sleeve_weights=C.IT10_USE_SLEEVE_WEIGHTS,
        max_sector_concurrent=C.MAX_SECTOR_CONCURRENT,
        max_single_pos_frac=C.IT10_MAX_SINGLE_POS_FRAC,
        n_trials=82,
    )
    dt10 = dt9 + (time.perf_counter() - t)

    runtimes = {
        "Iter 0": dt0, "Iter 0b": dt0b, "Iter 1": dt1, "Iter 2": dt2, "Iter 3": dt3,
        "Iter 4": dt4, "Iter 5": dt5, "Iter 6": dt6, "Iter 7": dt7, "Iter 8": dt8,
        "Iter 9": dt9, "Iter 10": dt10,
    }

    stages = [
        ("iter0", "Iter 0: Baseline v6 (N=90)", df0, 90, None, None),
        ("iter0b", "Iter 0b: Clean Math (N=4)", df0b, 4, None, None),
        ("iter1", "Iter 1: Osler + cR<=0.28 (N=8)", df1, 8, C.MAX_SECTOR_CONCURRENT, None),
        ("iter2", "Iter 2: +Corwin-Schultz + StockRS (N=14)", df2, 14, C.MAX_SECTOR_CONCURRENT, None),
        ("iter3", "Iter 3: +Kaminski-Lo Adaptive RR (N=19)", df3_raw, 19, C.MAX_SECTOR_CONCURRENT, None),
        ("iter4", "Iter 4: +Barroso Vol + DM Breadth (N=24)", df4, 24, C.MAX_SECTOR_CONCURRENT, None),
        ("iter5", "Iter 5: +Uniqueness Ensemble & Kelly (N=40)", df5_kept, 40, C.MAX_SECTOR_CONCURRENT, None),
        ("iter6", "Iter 6: +Volume Conviction Tilt (N=46)", df6, 46, C.MAX_SECTOR_CONCURRENT, None),
        ("iter7", "Iter 7: +RMZ ResMom+52W+FIP+BNS (N=55)", df7, 55, C.MAX_SECTOR_CONCURRENT, None),
        ("iter8", "Iter 8: +India VIX VRP + ScaleOut (N=64)", df8, 64, C.MAX_SECTOR_CONCURRENT, None),
        ("iter9", "Iter 9: +Venn-Abers Calibrated RMZ (N=74, Fixed Rs1k)", df9, 74, C.MAX_SECTOR_CONCURRENT, None),
        ("iter10", "Iter 10: +Grossman-Zhou 10% DD Compound (N=82)", df10, 82, C.MAX_SECTOR_CONCURRENT, port10_cfg),
    ]

    header = "| Version | n | Win% (Block 95% CI) | Gross avgR | Net avgR | Net PnL (Rs) | Sharpe | Max DD | Calmar | PF | DSR |"
    sep = "|---|---|---|---|---|---|---|---|---|---|---|"

    summary_json = {}
    for wkey, wname, cond in [
        ("wf_2023_2025", "Purged Walk-Forward OOS (2023–2025)", lambda d: (d["year"] >= 2023) & (d["year"] <= 2025)),
        ("holdout_2026", "Untouched Holdout (2026-01-01 to 2026-10-01)", lambda d: d["year"] == 2026),
        ("combined_2023_2026", "Combined True OOS (2023–2026-10-01)", lambda d: d["year"] >= 2023),
    ]:
        P(f"## {wname}")
        P(header)
        P(sep)
        summary_json[wkey] = []
        for sid, lbl, df_r, nt, ms, pv2 in stages:
            sub = df_r[cond(df_r)]
            m = summarize(sub, lbl, n_trials=nt, max_sec=ms, return_series=(wkey == "combined_2023_2026"), port_v2_cfg=pv2)
            m["id"] = sid
            m["runtime_s"] = round(runtimes.get(lbl.split(":")[0], dt8), 2)
            P(md_row(m))
            summary_json[wkey].append(m)
        P("")

    # Paired difference tests
    d5_oos = df5_kept[df5_kept["year"] >= 2023]
    d9_oos = df9[df9["year"] >= 2023]
    d0_oos = df0[(df0["year"] >= 2023) & df0["outcome"].isin(["win", "loss"])]
    wr_lo5, wr_hi5 = paired_block_diff_ci(d9_oos, d5_oos, "win_rate")
    rn_lo5, rn_hi5 = paired_block_diff_ci(d9_oos, d5_oos, "r_net")
    wr_lo0, wr_hi0 = paired_block_diff_ci(d9_oos, d0_oos, "win_rate")
    rn_lo0, rn_hi0 = paired_block_diff_ci(d9_oos, d0_oos, "r_net")
    P(f"**Paired Monthly-Block 95% Diff CI (Iter 9/10 vs Iter 5, 2023–2026):** Win% `{wr_lo5:+.1f} to {wr_hi5:+.1f} pts` | Net avgR `{rn_lo5:+.3f} to {rn_hi5:+.3f}`")
    P(f"**Paired Monthly-Block 95% Diff CI (Iter 9/10 vs Iter 0, 2023–2026):** Win% `{wr_lo0:+.1f} to {wr_hi0:+.1f} pts` | Net avgR `{rn_lo0:+.3f} to {rn_hi0:+.3f}`\n")

    # ---- Freeze serialized pre-2026 models & run Live Q4 2026 window (2026-10-02 -> 2026-12-11) ----
    print("[Freeze] Serializing expanding purged fold models into models/frozen_engine_v2/...")
    manifest = train_and_freeze_models(frames_dir=DEFAULT_FRAMES_DIR, workers=4)
    print(f"  Frozen manifest folds: {list(manifest['folds'].keys())}")

    print("[Live Q4 2026] Evaluating frozen Iter 5 vs Iter 10 on unseen 2026-10-02..2026-12-11 (extended_2026q4)...")
    q4_i5_df, q4_i5_sum = execute_frozen_engine("iter5", "2026-10-02", "2026-12-11", frames_dir=EXTENDED_FRAMES_DIR, capital=300_000.0, use_compounding=False)
    q4_i10_fixed_df, q4_i10_fixed_sum = execute_frozen_engine("iter10", "2026-10-02", "2026-12-11", frames_dir=EXTENDED_FRAMES_DIR, capital=300_000.0, use_compounding=False)
    q4_i10_comp_df, q4_i10_comp_sum = execute_frozen_engine("iter10", "2026-10-02", "2026-12-11", frames_dir=EXTENDED_FRAMES_DIR, capital=300_000.0, use_compounding=True)

    P("## Brand-New Unseen Live Window (2026-10-02 to 2026-12-11, Yahoo Finance Extended)")
    P("| Frozen Engine | n (taken/open) | Win% | Net avgR | Net PnL (Rs) | Sharpe | Max DD | Calmar | PF | DSR |")
    P("|---|---|---|---|---|---|---|---|---|---|")
    for lbl_q, sq in [
        ("Frozen Iter 5 (Fixed Rs1k)", q4_i5_sum),
        ("Frozen Iter 10 (Fixed Rs1k)", q4_i10_fixed_sum),
        ("Frozen Iter 10 (GZ-Compound Rs3L)", q4_i10_comp_sum),
    ]:
        P(f"| {lbl_q} | {sq['taken']} ({sq['open_trades']} open) | {sq['win_pct']:.1f}% | {sq['net_r']:+.3f} | {sq['net_pnl']:+,.0f} | {sq['sharpe']:.2f} | {sq['max_dd_pct']:.1f}% | {sq['calmar']:.2f} | {sq['profit_factor']:.2f} | {sq['dsr_prob']:.3f} |")
    P("")

    # Save CSVs (attach Iter 10 simulated compounding sizes into iter10_trades.csv)
    for sid, _, df_r, nt, ms, pv2 in stages:
        if pv2 is not None:
            oos_only = df_r[df_r["year"] >= 2023].copy()
            sim_res = simulate_portfolio_v2(oos_only, cfg=pv2)
            sim_res["trades"].to_csv(OUT_DIR / f"{sid}_trades.csv", index=False)
        else:
            df_r.to_csv(OUT_DIR / f"{sid}_trades.csv", index=False)

    # Combo & Side Breakdown
    combo_rows = []
    side_rows = []
    for sid, lbl, df_r, _, _, _ in stages:
        sub_all = df_r[(df_r["year"] >= 2023) & df_r["outcome"].isin(["win", "loss"])]
        for c in ("DIT15", "WIT", "MIT", "RMZ"):
            sc = sub_all[sub_all["combo"] == c]
            if sc.empty and c == "RMZ" and sid not in ("iter7", "iter8", "iter9", "iter10"):
                continue
            wr = 100.0 * float((sc["outcome"] == "win").mean()) if len(sc) else 0.0
            nr = float(sc["r_net"].mean()) if len(sc) else 0.0
            pnl = float(sc["rs_net"].sum()) if len(sc) else 0.0
            combo_rows.append(dict(id=sid, label=lbl, combo=c, n=len(sc), win_pct=round(wr, 1), net_r=round(nr, 3), net_rs=round(pnl, 2)))
        for tp in ("demand", "supply"):
            st = sub_all[sub_all["type"] == tp]
            wr = 100.0 * float((st["outcome"] == "win").mean()) if len(st) else 0.0
            nr = float(st["r_net"].mean()) if len(st) else 0.0
            pnl = float(st["rs_net"].sum()) if len(st) else 0.0
            side_rows.append(dict(id=sid, label=lbl, side=tp, n=len(st), win_pct=round(wr, 1), net_r=round(nr, 3), net_rs=round(pnl, 2)))

    yearly_rows = []
    for yr in (2023, 2024, 2025, 2026):
        yr_d = {"year": yr}
        for key, d_src in [("iter0", df0), ("iter5", df5_kept), ("iter9", df9), ("iter10", df10)]:
            s = d_src[(d_src["year"] == yr) & d_src["outcome"].isin(["win", "loss"])]
            wr = 100.0 * float((s["outcome"] == "win").mean()) if len(s) else 0.0
            pnl = float(s["rs_net"].sum()) if len(s) else 0.0
            nr = float(s["r_net"].mean()) if len(s) else 0.0
            yr_d[key] = dict(n=len(s), win_pct=round(wr, 1), net_r=round(nr, 3), net_rs=round(pnl, 2))
        yearly_rows.append(yr_d)

    lr_coefs = pd.Series(m5_26["lr"].coef_[0], index=META_FEATURES)
    et_imp = pd.Series(m5_26["et"].feature_importances_, index=META_FEATURES) if m5_26["et"] is not None else pd.Series(0.0, index=META_FEATURES)
    feat_rows = [
        dict(feature=f, lr_weight=round(float(lr_coefs[f]), 4), et_importance=round(float(et_imp[f]), 4))
        for f in lr_coefs.abs().sort_values(ascending=False).index
    ]

    cal_bins = []
    df_cal_src = pd.concat([df5_all, df9_all_r], ignore_index=True)
    if not df_cal_src.empty:
        df_cal_src["bin"] = pd.qcut(df_cal_src["p_hat"], q=5, labels=False, duplicates="drop")
        for b_id, g in df_cal_src.groupby("bin", sort=True):
            cal_bins.append(dict(
                bin=int(b_id) + 1,
                n=len(g),
                pred_win_pct=round(100.0 * float(g["p_hat"].mean()), 1),
                actual_win_pct=round(100.0 * float((g["outcome"] == "win").mean()), 1),
                avg_net_r=round(float(g["r_net"].mean()), 3),
                avg_exp_r=round(float(g["exp_net_r"].mean()), 3),
            ))

    monthly_hm = {}
    for sid, d_src in [("iter10", df10), ("iter5", df5_kept), ("iter0", df0)]:
        s = d_src[(d_src["year"] >= 2023) & d_src["outcome"].isin(["win", "loss"])].copy()
        s["m"] = pd.to_datetime(s["entry_time"]).dt.month
        monthly_hm[sid] = [
            dict(
                year=int(yr), month=int(mo), n=len(g),
                win_pct=round(100.0 * float((g["outcome"] == "win").mean()), 1),
                net_rs=round(float(g["rs_net"].sum()), 2),
                net_r=round(float(g["r_net"].mean()), 3),
            )
            for (yr, mo), g in s.groupby(["year", "m"])
        ]

    b_sub = breadth_df[breadth_df.index >= pd.Timestamp("2021-01-01")].resample("W-FRI").last().dropna(how="all")
    regime_timeline = [
        dict(
            date=idx.strftime("%Y-%m-%d"),
            nifty=round(float(r["nifty_close"]), 2) if pd.notna(r["nifty_close"]) else None,
            breadth_50dma=round(float(r["breadth_50dma"] * 100.0), 1) if pd.notna(r["breadth_50dma"]) else None,
            barroso_vol_ratio=round(float(r["barroso_vol_ratio"]), 3) if pd.notna(r["barroso_vol_ratio"]) else 1.0,
            dm_crash=int(r["dm_crash_flag"]) if pd.notna(r["dm_crash_flag"]) else 0,
        )
        for idx, r in b_sub.iterrows()
    ]

    dash = {
        "generated_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "universe_size": 503,
        "initial_capital": 300_000.0,
        "cost_round_trip_pct": 0.20,
        "runtimes": {k: round(v, 2) for k, v in runtimes.items()},
        "summary": summary_json,
        "live_q4_2026": {
            "iter5": q4_i5_sum,
            "iter10_fixed": q4_i10_fixed_sum,
            "iter10_compound": q4_i10_comp_sum,
        },
        "paired_diff": {
            "vs_iter5_win_ci": [round(wr_lo5, 1), round(wr_hi5, 1)],
            "vs_iter5_netr_ci": [round(rn_lo5, 3), round(rn_hi5, 3)],
            "vs_iter0_win_ci": [round(wr_lo0, 1), round(wr_hi0, 1)],
            "vs_iter0_netr_ci": [round(rn_lo0, 3), round(rn_hi0, 3)],
        },
        "combo_breakdown": combo_rows,
        "side_breakdown": side_rows,
        "yearly_progression": yearly_rows,
        "feature_weights": feat_rows,
        "calibration_bins": cal_bins,
        "monthly_heatmap": monthly_hm,
        "regime_timeline": regime_timeline,
        "trades": {
            "iter10": _serialize_trades(df10[df10["year"] >= 2023]),
            "iter5": _serialize_trades(df5_kept[df5_kept["year"] >= 2023]),
            "iter0": _serialize_trades(df0[df0["year"] >= 2023]),
        },
    }
    (OUT_DIR / "dashboard_data.json").write_text(json.dumps(dash), encoding="utf-8")
    (OUT_DIR / "ITERATION_REPORT_V3.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved V3 Report -> {OUT_DIR / 'ITERATION_REPORT_V3.md'} ({time.perf_counter()-t_start:.1f}s)")


if __name__ == "__main__":
    main()
