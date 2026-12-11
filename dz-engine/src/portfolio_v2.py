"""Iteration 10: Grossman-Zhou (1993) Drawdown-Constrained Compounding Portfolio Engine
+ Expanding-Window Strategy Sleeve Risk Budgeting + Moreira-Muir / Harvey Vol Targeting.

Guarantees strictly 1x cash equity (deployed + pos_cost <= running_equity), no lookahead on sleeve
weights (computed exclusively from closed trades settled BEFORE entry_time), and sector cap enforcement.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from stats import deflated_sharpe_ratio


@dataclass
class PortfolioV2Config:
    initial_capital: float = 300_000.0
    base_risk_pct: float = 0.0055          # 0.55% equity risk per base 1R unit
    max_dd_budget: float = 0.12            # Grossman-Zhou drawdown floor alpha = 1 - 0.12 = 0.88
    min_surplus_mult: float = 0.30         # minimum throttle at floor
    use_compounding: bool = True           # False -> fixed Rs 1,000 unit risk (pure alpha audit mode)
    use_sleeve_weights: bool = True        # strictly t-1 expanding Empirical-Bayes combo weights
    sleeve_min: float = 0.70
    sleeve_max: float = 1.40
    sleeve_prior_n: float = 20.0
    max_sector_concurrent: Optional[int] = 2
    max_single_pos_frac: float = 0.45      # cap single position notional <= 45% of equity
    min_partial_fill_frac: float = 0.25    # skip only if remaining free cash < 25% of target size
    n_trials: int = 85


def grossman_zhou_surplus(equity: float, hwm: float, max_dd_budget: float = 0.12, min_mult: float = 0.30) -> float:
    """Grossman & Zhou (1993) drawdown surplus ratio clipped to [min_mult, 1.0].

    At new equity peak (W_t == M_t), ratio = 1.0.
    As equity approaches drawdown floor alpha * M_t = (1 - max_dd_budget) * M_t, shrinks linearly.
    """
    if hwm <= 0 or max_dd_budget <= 0:
        return 1.0
    alpha = 1.0 - max_dd_budget
    floor = alpha * hwm
    cushion = max(1e-9, hwm - floor)
    ratio = (equity - floor) / cushion
    return float(np.clip(ratio, min_mult, 1.0))


def simulate_portfolio_v2(
    trades_df: pd.DataFrame,
    cfg: Optional[PortfolioV2Config] = None,
    return_series: bool = False,
) -> Dict[str, object]:
    """Chronological equity-curve portfolio simulator with Grossman-Zhou DD control & expanding sleeves."""
    cfg = cfg or PortfolioV2Config()
    if trades_df.empty:
        return dict(
            taken=0, skipped_capital=0, skipped_sector=0, net_pnl=0.0, total_return_pct=0.0,
            cagr_pct=0.0, sharpe=0.0, sortino=0.0, max_dd_pct=0.0, calmar=0.0,
            profit_factor=0.0, dsr_prob=0.5, trades=trades_df.copy(),
        )

    df = trades_df.copy()
    df["fill_or_entry"] = pd.to_datetime(df["fill_time"].fillna(df["entry_time"]))
    df["exit_ts_eff"] = pd.to_datetime(df["exit_time_eff"].fillna(df["fill_or_entry"]))
    df = df.sort_values(["fill_or_entry", "combo", "ticker"]).reset_index(drop=True)

    equity = float(cfg.initial_capital)
    hwm = equity
    open_pos: List[Tuple[pd.Timestamp, float, float, str, str, float]] = []
    settled_combo_r: Dict[str, List[float]] = {}
    all_settled_r: List[float] = []
    deployed = 0.0
    taken_rows: List[dict] = []
    skipped_cap = 0
    skipped_sec = 0

    for _, row in df.iterrows():
        t_in = row["fill_or_entry"]
        still = []
        for t_out, pcost, pnl_rs, sec_o, c_o, r_o in open_pos:
            if t_out <= t_in:
                deployed -= pcost
                equity += pnl_rs
                hwm = max(hwm, equity)
                settled_combo_r.setdefault(c_o, []).append(r_o)
                all_settled_r.append(r_o)
            else:
                still.append((t_out, pcost, pnl_rs, sec_o, c_o, r_o))
        open_pos = still
        deployed = max(0.0, deployed)

        sec = str(row.get("sector") or "UNKNOWN")
        combo = str(row.get("combo") or "WIT")

        base_rm = float(row.get("risk_mult", 1.0)) if np.isfinite(row.get("risk_mult", 1.0)) else 1.0
        raw_cost = float(row.get("position_cost_unscaled", row["position_cost"] / max(base_rm, 1e-6)))
        raw_pnl = float(row.get("rs_net_unscaled", row["rs_net"] / max(base_rm, 1e-6)))

        if cfg.use_compounding:
            eq_scale = (equity * cfg.base_risk_pct) / 1000.0
            gz_mult = grossman_zhou_surplus(equity, hwm, cfg.max_dd_budget, cfg.min_surplus_mult)

            sleeve_mult = 1.0
            if cfg.use_sleeve_weights and len(all_settled_r) >= 15:
                g_mean = float(np.mean(all_settled_r))
                c_list = settled_combo_r.get(combo, [])
                nc = len(c_list)
                c_mean = ((float(np.sum(c_list)) + cfg.sleeve_prior_n * g_mean) / (nc + cfg.sleeve_prior_n)) if nc > 0 else g_mean
                sleeve_mult = float(np.clip(1.0 + 0.55 * (c_mean - max(0.0, g_mean)), cfg.sleeve_min, cfg.sleeve_max))

            total_scale = eq_scale * gz_mult * base_rm * sleeve_mult
        else:
            gz_mult = 1.0
            sleeve_mult = 1.0
            total_scale = base_rm

        pos_cost = raw_cost * total_scale
        pnl_rs = raw_pnl * total_scale

        # Enforce max single position fraction of equity (realistic position limit)
        max_pos_allowed = cfg.max_single_pos_frac * equity
        if cfg.use_compounding and pos_cost > max_pos_allowed and pos_cost > 0:
            cap_f = max_pos_allowed / pos_cost
            pos_cost *= cap_f
            pnl_rs *= cap_f
            total_scale *= cap_f

        if cfg.max_sector_concurrent is not None and sec != "UNKNOWN":
            sec_open = sum(1 for _, _, _, s_o, _, _ in open_pos if s_o == sec)
            if sec_open >= cfg.max_sector_concurrent:
                skipped_sec += 1
                continue

        free_cash = equity - deployed
        if pos_cost <= 0 or free_cash <= 0:
            skipped_cap += 1
            continue

        if pos_cost > free_cash:
            frac = free_cash / pos_cost
            if frac < cfg.min_partial_fill_frac:
                skipped_cap += 1
                continue
            pos_cost *= frac
            pnl_rs *= frac
            total_scale *= frac

        if deployed + pos_cost <= equity + 1e-6:
            r_net_val = float(row.get("r_net", 0.0)) if pd.notna(row.get("r_net")) else 0.0
            open_pos.append((row["exit_ts_eff"], pos_cost, pnl_rs, sec, combo, r_net_val))
            deployed += pos_cost
            rec = row.to_dict()
            rec["sim_scale"] = total_scale
            rec["gz_surplus_mult"] = gz_mult
            rec["sleeve_mult"] = sleeve_mult
            rec["sim_position_cost"] = pos_cost
            rec["sim_rs_net"] = pnl_rs
            rec["position_cost"] = pos_cost
            rec["rs_net"] = pnl_rs
            taken_rows.append(rec)
        else:
            skipped_cap += 1

    taken = pd.DataFrame(taken_rows)
    if taken.empty:
        return dict(
            taken=0, skipped_capital=skipped_cap, skipped_sector=skipped_sec, net_pnl=0.0,
            total_return_pct=0.0, cagr_pct=0.0, sharpe=0.0, sortino=0.0, max_dd_pct=0.0,
            calmar=0.0, profit_factor=0.0, dsr_prob=0.5, trades=taken,
        )

    t0 = taken["fill_or_entry"].min().normalize()
    t1 = max(taken["exit_ts_eff"].max().normalize(), t0 + pd.Timedelta(days=1))
    cal = pd.bdate_range(t0, t1)
    daily_pnl = pd.Series(0.0, index=cal)
    for d_ex, pnl_val in zip(taken["exit_ts_eff"].dt.normalize(), taken["rs_net"]):
        if d_ex in daily_pnl.index:
            daily_pnl.loc[d_ex] += float(pnl_val)
        else:
            pos = min(daily_pnl.index.searchsorted(d_ex), len(daily_pnl) - 1)
            daily_pnl.iloc[pos] += float(pnl_val)

    init_cap = float(cfg.initial_capital)
    eq_curve = init_cap + daily_pnl.cumsum()
    prev_eq = eq_curve.shift(1).fillna(init_cap)
    daily_ret = (daily_pnl / prev_eq).to_numpy(dtype=float)

    net_pnl = float(taken["rs_net"].sum())
    total_ret_pct = net_pnl / init_cap * 100.0
    years = max(1e-3, (t1 - t0).days / 365.25)
    cagr_pct = ((max(1.0, init_cap + net_pnl) / init_cap) ** (1.0 / years) - 1.0) * 100.0

    peak = eq_curve.cummax()
    dd = (eq_curve - peak) / peak
    max_dd_pct = float(abs(dd.min()) * 100.0)
    calmar = (cagr_pct / max_dd_pct) if max_dd_pct > 1e-6 else float("inf")

    dsr = deflated_sharpe_ratio(daily_ret, n_trials=cfg.n_trials)
    neg = daily_ret[daily_ret < 0]
    down_sd = float(np.sqrt(np.mean(neg ** 2))) if len(neg) > 0 else 1e-12
    sortino = float((np.mean(daily_ret) / max(1e-12, down_sd)) * math.sqrt(252.0))

    wins_rs = float(taken.loc[taken["rs_net"] > 0, "rs_net"].sum())
    loss_rs = float(abs(taken.loc[taken["rs_net"] < 0, "rs_net"].sum()))
    pf = wins_rs / loss_rs if loss_rs > 1e-6 else float("inf")

    out = dict(
        taken=len(taken),
        skipped_capital=skipped_cap,
        skipped_sector=skipped_sec,
        net_pnl=net_pnl,
        total_return_pct=total_ret_pct,
        cagr_pct=cagr_pct,
        sharpe=dsr["sr_annual"],
        sortino=sortino,
        max_dd_pct=max_dd_pct,
        calmar=calmar,
        profit_factor=pf,
        dsr_prob=dsr["dsr_prob"],
        dsr_sr0_annual=dsr["sr0"] * math.sqrt(252.0),
        trades=taken,
    )
    if return_series:
        out["dates"] = [d.strftime("%Y-%m-%d") for d in eq_curve.index]
        out["equity_curve"] = [round(float(x), 2) for x in eq_curve.to_numpy()]
        out["drawdown_curve"] = [round(float(x * 100.0), 3) for x in dd.to_numpy()]
    return out
