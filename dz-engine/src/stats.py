"""Statistical validation, honest block-bootstrapping, Deflated Sharpe Ratio, and portfolio simulation.

Implements:
- Politis & Romano (1994) style monthly-clustered block bootstrap CIs to account for
  cross-sectional market/sector correlation across 503 NSE stocks.
- Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR) correcting for non-normality
  (skewness, Pearson kurtosis), track-record length T, and selection bias across N trials.
- Chronological capital-constrained portfolio simulation (Sharpe, Sortino, Max DD, Calmar,
  Profit Factor, Sector concurrency limits).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

EULER_GAMMA = 0.5772156649015329


def block_bootstrap_ci(
    df: pd.DataFrame,
    metric: str = "win_rate",
    reps: int = 2000,
    seed: int = 42,
) -> Tuple[float, float]:
    """Monthly-clustered block bootstrap 95% CI so simultaneous market losses aren't treated as i.i.d."""
    if df.empty or len(df) < 2:
        return (float("nan"), float("nan"))
    d = df.copy()
    d["_ym"] = pd.to_datetime(d["entry_time"]).dt.to_period("M")
    groups = [g for _, g in d.groupby("_ym", sort=True)]
    m = len(groups)
    if m < 2:
        vals = (d["outcome"] == "win").to_numpy(dtype=float) if metric == "win_rate" else d[metric].to_numpy(dtype=float)
        rng = np.random.default_rng(seed)
        boots = rng.choice(vals, size=(reps, len(vals)), replace=True).mean(axis=1)
        scale = 100.0 if metric == "win_rate" else 1.0
        return float(np.percentile(boots, 2.5) * scale), float(np.percentile(boots, 97.5) * scale)

    if metric == "win_rate":
        block_sums = np.array([(g["outcome"] == "win").sum() for g in groups], dtype=float)
    else:
        block_sums = np.array([g[metric].sum() for g in groups], dtype=float)
    block_counts = np.array([len(g) for g in groups], dtype=float)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(reps, m))
    tot_sum = block_sums[idx].sum(axis=1)
    tot_n = np.maximum(1.0, block_counts[idx].sum(axis=1))
    est = tot_sum / tot_n
    if metric == "win_rate":
        est *= 100.0
    return float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def paired_block_diff_ci(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    metric: str = "net_r",
    reps: int = 2000,
    seed: int = 42,
) -> Tuple[float, float]:
    """Paired monthly-block bootstrap 95% CI for mean(A) - mean(B)."""
    if df_a.empty or df_b.empty:
        return (float("nan"), float("nan"))
    a = df_a.copy()
    b = df_b.copy()
    a["_ym"] = pd.to_datetime(a["entry_time"]).dt.to_period("M")
    b["_ym"] = pd.to_datetime(b["entry_time"]).dt.to_period("M")
    months = sorted(set(a["_ym"]).union(set(b["_ym"])))
    m = len(months)
    if m < 2:
        return (float("nan"), float("nan"))

    col = (lambda x: (x["outcome"] == "win").to_numpy(dtype=float) * 100.0) if metric == "win_rate" else (lambda x: x[metric].to_numpy(dtype=float))
    a_sums, a_cnts = np.zeros(m), np.zeros(m)
    b_sums, b_cnts = np.zeros(m), np.zeros(m)
    a_grp = {k: v for k, v in a.groupby("_ym")}
    b_grp = {k: v for k, v in b.groupby("_ym")}
    for i, ym in enumerate(months):
        if ym in a_grp:
            vals = col(a_grp[ym])
            a_sums[i], a_cnts[i] = vals.sum(), len(vals)
        if ym in b_grp:
            vals = col(b_grp[ym])
            b_sums[i], b_cnts[i] = vals.sum(), len(vals)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(reps, m))
    ma = a_sums[idx].sum(axis=1) / np.maximum(1.0, a_cnts[idx].sum(axis=1))
    mb = b_sums[idx].sum(axis=1) / np.maximum(1.0, b_cnts[idx].sum(axis=1))
    diff = ma - mb
    return float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))


def deflated_sharpe_ratio(
    returns: np.ndarray,
    n_trials: int = 1,
    trial_sr_var: Optional[float] = None,
) -> Dict[str, float]:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR).

    Args:
        returns: 1D array of periodic portfolio returns (e.g., daily or weekly).
        n_trials: number of independent strategy/parameter configurations tested.
        trial_sr_var: variance of Sharpe ratios across trials (defaults to 1/(T-1) if single run).
    Returns dict with sr_period, sr_annual_252, sr0, dsr_prob, skew, kurtosis, T.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    t = len(r)
    if t < 5:
        return dict(sr_period=0.0, sr_annual=0.0, sr0=0.0, dsr_prob=0.5, skew=0.0, kurtosis=3.0, T=t)

    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    if sd <= 1e-12:
        return dict(sr_period=0.0, sr_annual=0.0, sr0=0.0, dsr_prob=0.5, skew=0.0, kurtosis=3.0, T=t)

    sr = mu / sd
    z = (r - mu) / sd
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))  # Pearson kurtosis (normal = 3)

    if n_trials <= 1:
        sr0 = 0.0
    else:
        v_sr = trial_sr_var if (trial_sr_var is not None and trial_sr_var > 0) else (1.0 / (t - 1))
        p1 = min(1.0 - 1e-12, 1.0 - 1.0 / n_trials)
        p2 = min(1.0 - 1e-12, 1.0 - 1.0 / (n_trials * math.e))
        sr0 = math.sqrt(v_sr) * ((1.0 - EULER_GAMMA) * norm.ppf(p1) + EULER_GAMMA * norm.ppf(p2))

    denom_sq = 1.0 - skew * sr + ((kurt - 1.0) / 4.0) * (sr ** 2)
    denom = math.sqrt(max(1e-8, denom_sq))
    z_stat = (sr - sr0) * math.sqrt(t - 1.0) / denom
    dsr_prob = float(norm.cdf(z_stat))
    return dict(
        sr_period=sr,
        sr_annual=sr * math.sqrt(252.0),
        sr0=sr0,
        dsr_prob=dsr_prob,
        skew=skew,
        kurtosis=kurt,
        T=t,
    )


def simulate_portfolio(
    trades_df: pd.DataFrame,
    initial_capital: float = 300_000.0,
    max_sector_concurrent: Optional[int] = None,
    n_trials: int = 1,
    return_series: bool = False,
) -> Dict[str, object]:
    """Chronological capital-constrained portfolio simulation using net PnL and daily MTM equity curve."""
    if trades_df.empty:
        return dict(
            taken=0, skipped_capital=0, skipped_sector=0, net_pnl=0.0, total_return_pct=0.0,
            cagr_pct=0.0, sharpe=0.0, sortino=0.0, max_dd_pct=0.0, calmar=0.0,
            profit_factor=0.0, dsr_prob=0.5, trades=trades_df.copy(),
        )

    df = trades_df.copy()
    df["fill_or_entry"] = pd.to_datetime(df["fill_time"].fillna(df["entry_time"]))
    df["exit_ts_eff"] = pd.to_datetime(df["exit_time_eff"].fillna(df["fill_or_entry"]))
    df = df.sort_values(["fill_or_entry", "ticker"]).reset_index(drop=True)

    open_pos: List[Tuple[pd.Timestamp, float, str]] = []
    deployed = 0.0
    taken_idx: List[int] = []
    skipped_cap = 0
    skipped_sec = 0

    for idx, row in df.iterrows():
        t_in = row["fill_or_entry"]
        still = []
        for t_out, pos_cost, sec in open_pos:
            if t_out <= t_in:
                deployed -= pos_cost
            else:
                still.append((t_out, pos_cost, sec))
        open_pos = still

        pos_cost = float(row["position_cost"])
        sec = str(row.get("sector") or "UNKNOWN")
        if pos_cost > initial_capital:
            skipped_cap += 1
            continue
        if max_sector_concurrent is not None and sec != "UNKNOWN":
            sec_open = sum(1 for _, _, s in open_pos if s == sec)
            if sec_open >= max_sector_concurrent:
                skipped_sec += 1
                continue
        if deployed + pos_cost <= initial_capital + 1e-6:
            open_pos.append((row["exit_ts_eff"], pos_cost, sec))
            deployed += pos_cost
            taken_idx.append(idx)
        else:
            skipped_cap += 1

    taken = df.loc[taken_idx].copy()
    if taken.empty:
        return dict(
            taken=0, skipped_capital=skipped_cap, skipped_sector=skipped_sec, net_pnl=0.0,
            total_return_pct=0.0, cagr_pct=0.0, sharpe=0.0, sortino=0.0, max_dd_pct=0.0,
            calmar=0.0, profit_factor=0.0, dsr_prob=0.5, trades=taken,
        )

    # Realized daily equity curve over all trading days in span
    t0 = taken["fill_or_entry"].min().normalize()
    t1 = max(taken["exit_ts_eff"].max().normalize(), t0 + pd.Timedelta(days=1))
    cal = pd.bdate_range(t0, t1)
    daily_pnl = pd.Series(0.0, index=cal)
    exit_days = taken["exit_ts_eff"].dt.normalize()
    for d_ex, pnl_val in zip(exit_days, taken["rs_net"]):
        if d_ex in daily_pnl.index:
            daily_pnl.loc[d_ex] += float(pnl_val)
        else:
            pos = daily_pnl.index.searchsorted(d_ex)
            pos = min(pos, len(daily_pnl) - 1)
            daily_pnl.iloc[pos] += float(pnl_val)

    equity = initial_capital + daily_pnl.cumsum()
    prev_eq = equity.shift(1).fillna(initial_capital)
    daily_ret = (daily_pnl / prev_eq).to_numpy(dtype=float)

    net_pnl = float(taken["rs_net"].sum())
    total_ret_pct = net_pnl / initial_capital * 100.0
    years = max(1e-3, (t1 - t0).days / 365.25)
    cagr_pct = ((max(1.0, initial_capital + net_pnl) / initial_capital) ** (1.0 / years) - 1.0) * 100.0

    peak = equity.cummax()
    dd = (equity - peak) / peak
    max_dd_pct = float(abs(dd.min()) * 100.0)
    calmar = (cagr_pct / max_dd_pct) if max_dd_pct > 1e-6 else float("inf")

    dsr = deflated_sharpe_ratio(daily_ret, n_trials=n_trials)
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
        out["dates"] = [d.strftime("%Y-%m-%d") for d in equity.index]
        out["equity_curve"] = [round(float(x), 2) for x in equity.to_numpy()]
        out["drawdown_curve"] = [round(float(x * 100.0), 3) for x in dd.to_numpy()]
    return out
