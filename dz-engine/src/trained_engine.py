"""Frozen Production Quant Engine Serializer & Blind Out-of-Sample Inference Runner.

Strictly enforces temporal cutoff discipline:
  - Expanding fold models (`pre2023`, `pre2024`, `pre2025`, `pre2026`) are fitted ONLY on
    trades whose `entry_time < cutoff` AND `exit_time_eff < cutoff - 5d` (purged + embargoed).
  - Serializes frozen Iter 5 and Iter 10 models via joblib into `models/frozen_engine_v2/`
    with an explicit `manifest.json` audit trail.
  - `execute_frozen_engine(...)` loads ONLY frozen serialized artifacts + raw market data,
    never refitting or tuning on evaluation data, and replays every setup chronologically.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import config as C  # noqa: E402
from data import DEFAULT_FRAMES_DIR  # noqa: E402
from meta_model import MetaConfig, fit_meta_model, predict_meta_decisions, purged_train_indices  # noqa: E402
from meta_model_v2 import (  # noqa: E402
    apply_iter6_vol_tilt,
    apply_iter8_macro_tilt,
    fit_compact_rmz_meta,
    predict_compact_rmz_meta,
)
from portfolio import apply_iteration4_risk_budget  # noqa: E402
from portfolio_v2 import PortfolioV2Config, simulate_portfolio_v2  # noqa: E402
from stats import block_bootstrap_ci, simulate_portfolio  # noqa: E402
from strategies_v2 import EngineV2Spec, run_backtest_v2  # noqa: E402

FROZEN_DIR = ROOT / "models" / "frozen_engine_v2"


def base3_engine_spec(frames_dir: Path = DEFAULT_FRAMES_DIR) -> EngineV2Spec:
    return EngineV2Spec(
        name="Frozen_Base3",
        frames_dir=frames_dir,
        compat_mode=False,
        strict_no_lookahead=True,
        pre_breakout_atr=True,
        true_wick_half_body=False,
        osler_cushion=True,
        split_guard=True,
        dit15_min_strength=2,
        dit15_buffer_atr=0.2,
        max_cost_in_r=C.IT2_MAX_COST_IN_R,
        max_cs_spread=C.IT2_MAX_CS_SPREAD,
        min_dir_stock_rs=C.IT2_MIN_DIR_STOCK_RS,
        gap_slippage_pct=C.GAP_SLIPPAGE_PCT,
        regime_adaptive_rr=C.IT3_REGIME_ADAPTIVE_RR,
        vrp_adaptive_rr=False,
        macro_defensive_rr=False,
    )


def rmz_engine_spec(frames_dir: Path = DEFAULT_FRAMES_DIR) -> EngineV2Spec:
    return EngineV2Spec(
        name="Frozen_RMZ_V2",
        frames_dir=frames_dir,
        compat_mode=False,
        strict_no_lookahead=True,
        pre_breakout_atr=True,
        true_wick_half_body=False,
        osler_cushion=True,
        split_guard=True,
        max_cost_in_r=C.IT2_MAX_COST_IN_R,
        max_cs_spread=C.IT2_MAX_CS_SPREAD,
        min_dir_stock_rs=C.IT2_MIN_DIR_STOCK_RS,
        gap_slippage_pct=C.GAP_SLIPPAGE_PCT,
        rmz_rr=C.IT8_RMZ_BASE_RR,
        rmz_res_mom_min=C.IT7_RMZ_RES_MOM_MIN,
        rmz_52w_min=C.IT7_RMZ_52W_MIN,
        rmz_fip_max=C.IT7_RMZ_FIP_MAX,
        rmz_legout_rvol_min=C.IT7_RMZ_LEGOUT_RVOL_MIN,
        rmz_bns_max=C.IT7_RMZ_BNS_MAX,
        rmz_allow_supply=C.IT7_RMZ_ALLOW_SUPPLY,
        dedup_rmz_against_daily=True,
        regime_adaptive_rr=C.IT3_REGIME_ADAPTIVE_RR,
        vrp_adaptive_rr=C.IT8_VRP_ADAPTIVE_RR,
        macro_defensive_rr=True,
        scale_out_r=C.IT8_RMZ_SCALE_OUT_R,
        scale_frac=C.IT8_RMZ_SCALE_FRAC,
        be_lock_r=C.IT8_RMZ_BE_LOCK_R,
        be_combos=("RMZ",),
    )


def _iter5_meta_cfg() -> MetaConfig:
    return MetaConfig(
        c_reg=C.META_C_REG,
        shrinkage=C.META_SHRINKAGE,
        edge_min=C.META_EDGE_MIN,
        rank_min=C.META_RANK_MIN,
        kelly_mult=C.META_KELLY_MULT,
        vol_managed=True,
        embargo_days=C.META_EMBARGO_DAYS,
        use_uniqueness_weights=C.META_USE_UNIQUENESS,
        use_ensemble=C.META_USE_ENSEMBLE,
    )


def train_and_freeze_models(
    frames_dir: Path = DEFAULT_FRAMES_DIR,
    out_dir: Path = FROZEN_DIR,
    workers: int = 4,
) -> dict:
    """Train expanding purged fold models (pre2023..pre2026) and serialize to out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    df_b = run_backtest_v2(base3_engine_spec(frames_dir), combos=("DIT15", "WIT", "MIT"), workers=workers)
    df_b = df_b[df_b["outcome"].isin(["win", "loss"]) & (df_b["entry_time"] < pd.Timestamp("2026-01-01"))].copy()
    df_b_i4 = apply_iteration4_risk_budget(df_b, use_barroso=C.IT4_USE_BARROSO_VOL, use_dm_breadth=C.IT4_USE_DM_BREADTH)
    df_b_i4 = df_b_i4.sort_values("entry_time").reset_index(drop=True)

    df_r = run_backtest_v2(rmz_engine_spec(frames_dir), combos=("RMZ",), workers=workers)
    df_r = df_r[df_r["outcome"].isin(["win", "loss"]) & (df_r["entry_time"] < pd.Timestamp("2026-01-01"))].copy()
    df_r_i4 = apply_iteration4_risk_budget(df_r, use_barroso=C.IT4_USE_BARROSO_VOL, use_dm_breadth=C.IT4_USE_DM_BREADTH)
    df_r_i8 = apply_iter8_macro_tilt(apply_iter6_vol_tilt(df_r_i4)).sort_values("entry_time").reset_index(drop=True)

    mcfg5 = _iter5_meta_cfg()
    manifest = {
        "generated_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "embargo_days": C.META_EMBARGO_DAYS,
        "holdout_cutoff": "2026-01-01",
        "folds": {},
    }

    for fold_yr in (2023, 2024, 2025, 2026):
        tag = f"pre{fold_yr}"
        cutoff = pd.Timestamp(f"{fold_yr}-01-01")
        tr_b, _ = purged_train_indices(df_b_i4, cutoff, pd.Timestamp("2030-01-01"), embargo_days=C.META_EMBARGO_DAYS)
        tr_r, _ = purged_train_indices(df_r_i8, cutoff, pd.Timestamp("2030-01-01"), embargo_days=C.META_EMBARGO_DAYS)

        dtr_b = df_b_i4.iloc[tr_b].copy()
        dtr_r = df_r_i8.iloc[tr_r].copy()

        # Hard temporal integrity assertions
        emb = pd.Timedelta(days=C.META_EMBARGO_DAYS)
        assert pd.to_datetime(dtr_b["entry_time"]).max() < cutoff
        assert pd.to_datetime(dtr_b["exit_time_eff"]).max() < (cutoff - emb)
        assert pd.to_datetime(dtr_r["entry_time"]).max() < cutoff
        assert pd.to_datetime(dtr_r["exit_time_eff"]).max() < (cutoff - emb)

        m5 = fit_meta_model(dtr_b, mcfg5)
        mr = fit_compact_rmz_meta(
            dtr_r,
            c_reg=C.IT9_VA_C_REG,
            lam=C.IT9_VA_UNCERT_LAMBDA,
            keep_q=C.IT9_VA_KEEP_QUANTILE,
            kelly_amp=C.IT9_VA_KELLY_AMP,
            embargo_days=C.META_EMBARGO_DAYS,
        )
        joblib.dump({"model": m5, "cfg": mcfg5, "cutoff": str(cutoff)}, out_dir / f"iter5_{tag}.joblib")
        joblib.dump(
            {"base3_model": m5, "base3_cfg": mcfg5, "rmz_model": mr, "cutoff": str(cutoff)},
            out_dir / f"iter10_{tag}.joblib",
        )
        manifest["folds"][tag] = {
            "cutoff": str(cutoff),
            "base3_train_n": int(len(dtr_b)),
            "base3_max_entry": str(pd.to_datetime(dtr_b["entry_time"]).max()),
            "base3_max_exit": str(pd.to_datetime(dtr_b["exit_time_eff"]).max()),
            "rmz_train_n": int(len(dtr_r)),
            "rmz_max_entry": str(pd.to_datetime(dtr_r["entry_time"]).max()),
            "rmz_max_exit": str(pd.to_datetime(dtr_r["exit_time_eff"]).max()),
        }

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _fold_tag_for_year(yr: int) -> str:
    if yr <= 2023:
        return "pre2023"
    if yr == 2024:
        return "pre2024"
    if yr == 2025:
        return "pre2025"
    return "pre2026"


def execute_frozen_engine(
    version: str = "iter10",
    start_date: str = "2026-01-01",
    end_date: str = "2026-10-01",
    frames_dir: Path = DEFAULT_FRAMES_DIR,
    models_dir: Path = FROZEN_DIR,
    capital: float = 300_000.0,
    use_compounding: Optional[bool] = None,
    max_sector_concurrent: Optional[int] = 2,
    workers: int = 4,
) -> Tuple[pd.DataFrame, dict]:
    """Blind inference and chronological trade execution strictly using frozen serialized models.

    Never fits on evaluation data. Supports both `iter5` and `iter10` across any date range
    covered by `frames_dir` (including `kite_frames_dit15_long` and `extended_2026q4`).
    """
    ver = version.lower()
    if ver not in ("iter5", "iter10"):
        raise ValueError(f"Unsupported frozen version: {version}")

    t_start = pd.Timestamp(start_date)
    t_end = pd.Timestamp(end_date) + pd.Timedelta(hours=23, minutes=59, seconds=59)

    raw_b = run_backtest_v2(base3_engine_spec(frames_dir), combos=("DIT15", "WIT", "MIT"), workers=workers)
    sub_b_all = raw_b[(raw_b["entry_time"] >= t_start) & (raw_b["entry_time"] <= t_end)].copy()
    open_b = int((sub_b_all["outcome"] == "OPEN").sum()) if not sub_b_all.empty else 0
    sub_b = sub_b_all[sub_b_all["outcome"].isin(["win", "loss"])].copy()
    sub_b = apply_iteration4_risk_budget(sub_b, use_barroso=C.IT4_USE_BARROSO_VOL, use_dm_breadth=C.IT4_USE_DM_BREADTH)

    if ver == "iter5":
        parts = []
        for yr, g in sub_b.groupby("year", sort=True):
            tag = _fold_tag_for_year(int(yr))
            art = joblib.load(models_dir / f"iter5_{tag}.joblib")
            pred = predict_meta_decisions(art["model"], g, art["cfg"])
            parts.append(pred[pred["meta_keep"]])
        kept = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        comp_flag = False if use_compounding is None else bool(use_compounding)
        n_trials = 40
        open_r = 0
    else:
        raw_r = run_backtest_v2(rmz_engine_spec(frames_dir), combos=("RMZ",), workers=workers)
        sub_r_all = raw_r[(raw_r["entry_time"] >= t_start) & (raw_r["entry_time"] <= t_end)].copy()
        open_r = int((sub_r_all["outcome"] == "OPEN").sum()) if not sub_r_all.empty else 0
        sub_r = sub_r_all[sub_r_all["outcome"].isin(["win", "loss"])].copy()
        sub_r = apply_iter8_macro_tilt(
            apply_iter6_vol_tilt(
                apply_iteration4_risk_budget(sub_r, use_barroso=C.IT4_USE_BARROSO_VOL, use_dm_breadth=C.IT4_USE_DM_BREADTH)
            )
        )

        # Deduplicate RMZ vs Base3 daily setups on same (ticker, normalized entry day, side)
        b_parts = []
        r_parts = []
        for yr in sorted(set(sub_b["year"].tolist() if not sub_b.empty else []) | set(sub_r["year"].tolist() if not sub_r.empty else [])):
            tag = _fold_tag_for_year(int(yr))
            art = joblib.load(models_dir / f"iter10_{tag}.joblib")
            gb = sub_b[sub_b["year"] == yr]
            if not gb.empty:
                pb = predict_meta_decisions(art["base3_model"], gb, art["base3_cfg"])
                pb = apply_iter8_macro_tilt(apply_iter6_vol_tilt(pb[pb["meta_keep"]].copy()))
                b_parts.append(pb)
            gr = sub_r[sub_r["year"] == yr]
            if not gr.empty:
                pr = predict_compact_rmz_meta(art["rmz_model"], gr)
                r_parts.append(pr[pr["meta_keep"]].copy())
        kept_b = pd.concat(b_parts, ignore_index=True) if b_parts else pd.DataFrame()
        kept_r = pd.concat(r_parts, ignore_index=True) if r_parts else pd.DataFrame()
        if not kept_b.empty and not kept_r.empty:
            daily_keys = set(
                zip(
                    kept_b.loc[kept_b["combo"] == "MIT", "ticker"],
                    pd.to_datetime(kept_b.loc[kept_b["combo"] == "MIT", "entry_time"]).dt.normalize(),
                    kept_b.loc[kept_b["combo"] == "MIT", "type"],
                )
            )
            r_keys = list(zip(kept_r["ticker"], pd.to_datetime(kept_r["entry_time"]).dt.normalize(), kept_r["type"]))
            kept_r = kept_r[[k not in daily_keys for k in r_keys]].copy()
        kept = pd.concat([kept_b, kept_r], ignore_index=True)
        comp_flag = True if use_compounding is None else bool(use_compounding)
        n_trials = 82

    if kept.empty:
        return kept, dict(
            version=ver, window=f"{start_date}..{end_date}", candidates_resolved=0, open_trades=open_b + open_r,
            taken=0, win_pct=0.0, net_r=0.0, net_pnl=0.0, sharpe=0.0, max_dd_pct=0.0, calmar=0.0, profit_factor=0.0, dsr_prob=0.5,
        )

    kept = kept.sort_values(["entry_time", "combo", "ticker"]).reset_index(drop=True)
    if ver == "iter5" and not comp_flag:
        port = simulate_portfolio(kept, initial_capital=capital, max_sector_concurrent=max_sector_concurrent, n_trials=n_trials, return_series=True)
    else:
        pcfg = PortfolioV2Config(
            initial_capital=capital,
            base_risk_pct=C.IT10_BASE_RISK_PCT,
            max_dd_budget=C.IT10_MAX_DD_BUDGET,
            min_surplus_mult=C.IT10_MIN_SURPLUS_MULT,
            use_compounding=comp_flag,
            use_sleeve_weights=C.IT10_USE_SLEEVE_WEIGHTS,
            max_sector_concurrent=max_sector_concurrent,
            max_single_pos_frac=C.IT10_MAX_SINGLE_POS_FRAC,
            n_trials=n_trials,
        )
        port = simulate_portfolio_v2(kept, cfg=pcfg, return_series=True)

    taken_df = port.pop("trades")
    w_pct = 100.0 * float((taken_df["outcome"] == "win").mean()) if not taken_df.empty else 0.0
    ci_lo, ci_hi = block_bootstrap_ci(taken_df, "win_rate") if len(taken_df) >= 2 else (0.0, 0.0)
    summary = dict(
        version=ver,
        compounding=comp_flag,
        window=f"{start_date}..{end_date}",
        candidates_resolved=len(kept),
        open_trades=open_b + open_r,
        taken=int(port["taken"]),
        skipped_capital=int(port["skipped_capital"]),
        skipped_sector=int(port["skipped_sector"]),
        win_pct=round(w_pct, 2),
        win_ci=f"[{ci_lo:.0f}-{ci_hi:.0f}]",
        gross_r=round(float(taken_df["r_gross"].mean()), 4) if not taken_df.empty else 0.0,
        net_r=round(float(taken_df["r_net"].mean()), 4) if not taken_df.empty else 0.0,
        net_pnl=round(float(port["net_pnl"]), 2),
        total_return_pct=round(float(port["total_return_pct"]), 2),
        cagr_pct=round(float(port["cagr_pct"]), 2),
        sharpe=round(float(port["sharpe"]), 3),
        sortino=round(float(port["sortino"]), 3),
        max_dd_pct=round(float(port["max_dd_pct"]), 2),
        calmar=round(float(port["calmar"]), 3),
        profit_factor=round(float(port["profit_factor"]), 3),
        dsr_prob=round(float(port["dsr_prob"]), 4),
    )
    return taken_df, summary
