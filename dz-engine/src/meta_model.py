"""Iteration 5: Sample-Uniqueness Weighted Purged Ensemble Meta-Labeling,
Empirical-Bayes Hierarchical Combo Priors, and Rank-Stabilized Fractional Kelly.

Implements Lopez de Prado (2018) AFML Ch. 4 (Average Uniqueness), Ch. 7 (Purged CV),
and Ch. 10 (Bet Sizing), plus Efron & Morris (1975) Empirical-Bayes shrinkage.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

META_FEATURES = [
    "log_cost_r",
    "cs_spread_20d",
    "eff_cost_in_r",
    "yz_impulse_z",
    "yz_coil_ratio",
    "gk_compression",
    "htf_yz_impulse_z",
    "htf_base_to_leg",
    "ltf_base_to_leg",
    "ltf_base_count",
    "overlap_frac",
    "ltf_strength",
    "log_zone_age",
    "trend_aligned",
    "trend_vr4",
    "mkt_yz_vol_ratio",
    "barroso_vol_ratio",
    "dir_mkt_tsmom",
    "dir_sector_rel_63",
    "dir_stock_rs_63",
    "dir_breadth_50",
    "dm_crash_flag",
    "is_demand",
    "rr_target",
]


def extract_meta_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build strictly zero-leakage feature matrix known at entry_time."""
    X = pd.DataFrame(index=df.index)
    X["log_cost_r"] = np.log1p(np.clip(df["cost_in_r"].to_numpy(dtype=float), 0.0, 5.0))
    X["cs_spread_20d"] = np.clip(df["cs_spread_20d"].to_numpy(dtype=float), 0.0, 0.05) if "cs_spread_20d" in df else 0.008
    X["eff_cost_in_r"] = np.clip(df["eff_cost_in_r"].to_numpy(dtype=float), 0.0, 4.0) if "eff_cost_in_r" in df else X["log_cost_r"]
    X["yz_impulse_z"] = np.clip(df["yz_impulse_z"].to_numpy(dtype=float), 0.0, 8.0)
    X["yz_coil_ratio"] = np.clip(df["yz_coil_ratio"].to_numpy(dtype=float), 0.0, 5.0)
    X["gk_compression"] = np.clip(df["gk_compression"].to_numpy(dtype=float), 0.1, 4.0) if "gk_compression" in df else 1.0
    X["htf_yz_impulse_z"] = np.clip(df["htf_yz_impulse_z"].to_numpy(dtype=float), 0.0, 8.0)
    X["htf_base_to_leg"] = np.clip(df["htf_base_to_leg"].to_numpy(dtype=float), 0.0, 3.0)
    X["ltf_base_to_leg"] = np.clip(df["ltf_base_to_leg"].to_numpy(dtype=float), 0.0, 2.0)
    X["ltf_base_count"] = df["ltf_base_count"].to_numpy(dtype=float)
    X["overlap_frac"] = df["overlap_frac"].to_numpy(dtype=float)
    X["ltf_strength"] = df["ltf_strength"].to_numpy(dtype=float)
    age = np.where(pd.notna(df["zone_age_bars"]), df["zone_age_bars"].to_numpy(dtype=float), 10.0)
    X["log_zone_age"] = np.log1p(np.maximum(0.0, age))
    X["trend_aligned"] = df["trend_aligned"].to_numpy(dtype=float)
    X["trend_vr4"] = np.clip(df["trend_vr4"].to_numpy(dtype=float), 0.1, 4.0)
    X["mkt_yz_vol_ratio"] = np.clip(df["mkt_yz_vol_ratio"].to_numpy(dtype=float), 0.3, 3.5)
    X["barroso_vol_ratio"] = np.clip(df["barroso_vol_ratio"].to_numpy(dtype=float), 0.4, 3.0) if "barroso_vol_ratio" in df else 1.0
    X["dir_mkt_tsmom"] = np.clip(df["dir_mkt_tsmom"].to_numpy(dtype=float), -2.5, 2.5)
    X["dir_sector_rel_63"] = np.clip(df["dir_sector_rel_63"].to_numpy(dtype=float), -0.5, 0.5)
    X["dir_stock_rs_63"] = np.clip(df["dir_stock_rs_63"].to_numpy(dtype=float), -0.8, 1.0) if "dir_stock_rs_63" in df else 0.0
    X["dir_breadth_50"] = np.clip(df["dir_breadth_50"].to_numpy(dtype=float), 0.0, 1.0) if "dir_breadth_50" in df else 0.5
    X["dm_crash_flag"] = df["dm_crash_flag"].to_numpy(dtype=float) if "dm_crash_flag" in df else 0.0
    X["is_demand"] = df["is_demand"].to_numpy(dtype=float)
    X["rr_target"] = df["rr_target"].to_numpy(dtype=float)
    return X[META_FEATURES]


def compute_sample_uniqueness(df: pd.DataFrame) -> np.ndarray:
    """Lopez de Prado (2018) Ch. 4 Average Uniqueness u_bar_i = mean_{t in T_i}(1 / c_t).

    Computes daily label concurrency c_t over active [entry_day, exit_day] intervals.
    """
    n = len(df)
    if n == 0:
        return np.array([], dtype=float)
    t_in = pd.to_datetime(df["entry_time"]).dt.normalize()
    t_out = pd.to_datetime(df["exit_time_eff"].fillna(t_in)).dt.normalize()
    t_out = np.maximum(t_in.to_numpy(dtype="datetime64[D]"), t_out.to_numpy(dtype="datetime64[D]"))
    t_in_d = t_in.to_numpy(dtype="datetime64[D]")

    d0 = t_in_d.min()
    d1 = t_out.max()
    total_days = int((d1 - d0) / np.timedelta64(1, "D")) + 1
    if total_days <= 1:
        return np.ones(n, dtype=float)

    s_idx = ((t_in_d - d0) / np.timedelta64(1, "D")).astype(int)
    e_idx = ((t_out - d0) / np.timedelta64(1, "D")).astype(int)

    # Difference array for O(N + D) concurrency calculation
    diff = np.zeros(total_days + 1, dtype=np.int64)
    np.add.at(diff, s_idx, 1)
    np.add.at(diff, e_idx + 1, -1)
    concurrency = np.cumsum(diff[:-1])
    inv_c = np.where(concurrency > 0, 1.0 / np.maximum(concurrency, 1), 1.0)
    prefix_inv = np.concatenate([[0.0], np.cumsum(inv_c)])

    spans = np.maximum(1, e_idx - s_idx + 1)
    u_bar = (prefix_inv[e_idx + 1] - prefix_inv[s_idx]) / spans
    # Normalize mean weight to 1.0 so regularization C keeps consistent scale
    mean_u = float(np.mean(u_bar))
    return u_bar / mean_u if mean_u > 0 else np.ones(n, dtype=float)


def purged_train_indices(
    df: pd.DataFrame,
    val_start: pd.Timestamp,
    val_end: pd.Timestamp,
    embargo_days: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (train_idx, val_idx) with strict purging of overlapping lifespans + embargo."""
    t_in = pd.to_datetime(df["entry_time"])
    t_out = pd.to_datetime(df["exit_time_eff"].fillna(t_in))
    emb = pd.Timedelta(days=embargo_days)

    val_mask = (t_in >= val_start) & (t_in < val_end)
    before_mask = t_in < val_start
    no_overlap = t_out < (val_start - emb)
    train_mask = before_mask & no_overlap
    return np.flatnonzero(train_mask.to_numpy()), np.flatnonzero(val_mask.to_numpy())


def kelly_metrics(
    p_hat: np.ndarray,
    rr_target: np.ndarray,
    cost_in_r: np.ndarray,
    mkt_vol_ratio: np.ndarray,
    kelly_mult: float = 2.0,
    vol_managed: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (expected_net_r, kelly_frac, risk_multiplier) for each trade."""
    w_pay = np.maximum(0.05, rr_target - cost_in_r)
    l_cost = 1.0 + cost_in_r
    odds = w_pay / l_cost

    exp_net_r = p_hat * w_pay - (1.0 - p_hat) * l_cost
    f_kelly = np.maximum(0.0, (p_hat * odds - (1.0 - p_hat)) / np.maximum(odds, 1e-6))

    vol_scale = (1.0 / np.clip(mkt_vol_ratio, 0.65, 1.8)) if vol_managed else np.ones_like(f_kelly)
    raw_mult = np.clip(0.55 + kelly_mult * f_kelly, 0.50, 1.50) * vol_scale
    risk_mult = np.clip(raw_mult, 0.45, 1.60)
    return exp_net_r, f_kelly, risk_mult


@dataclass
class MetaConfig:
    c_reg: float = 0.03
    shrinkage: float = 0.30
    edge_min: float = 0.00
    rank_min: float = 0.25         # drop only bottom q_cut if edge_min also soft-blocks, preventing intercept collapse
    kelly_mult: float = 1.8
    vol_managed: bool = True
    embargo_days: int = 5
    use_uniqueness_weights: bool = True
    use_ensemble: bool = True
    et_weight: float = 0.30
    combo_prior_m: float = 15.0


def _hierarchical_combo_priors(df_train: pd.DataFrame, weights: np.ndarray, m: float = 15.0) -> Tuple[float, Dict[str, float]]:
    y = (df_train["outcome"] == "win").astype(float).to_numpy()
    w_sum = float(np.sum(weights))
    global_prior = float(np.sum(weights * y) / w_sum) if w_sum > 0 else 0.40
    priors: Dict[str, float] = {}
    for c in ("DIT15", "WIT", "MIT"):
        mask = (df_train["combo"] == c).to_numpy()
        wc = float(np.sum(weights[mask]))
        yc = float(np.sum(weights[mask] * y[mask]))
        priors[c] = (yc + m * global_prior) / (wc + m)
    return global_prior, priors


def fit_meta_model(
    df_train: pd.DataFrame,
    cfg: MetaConfig,
) -> dict:
    """Fit uniqueness-weighted L2 Logistic (+ optional shallow ExtraTrees) + hierarchical combo priors."""
    X = extract_meta_features(df_train)
    y = (df_train["outcome"] == "win").astype(int).to_numpy()
    u_weights = compute_sample_uniqueness(df_train) if cfg.use_uniqueness_weights else np.ones(len(df_train), dtype=float)
    global_prior, combo_priors = _hierarchical_combo_priors(df_train, u_weights, m=cfg.combo_prior_m)

    imp = SimpleImputer(strategy="median")
    sc = StandardScaler()
    X_imp = imp.fit_transform(X)
    X_sc = sc.fit_transform(X_imp)

    lr = LogisticRegression(C=cfg.c_reg, max_iter=1000, random_state=42)
    lr.fit(X_sc, y, sample_weight=u_weights)

    et = None
    if cfg.use_ensemble:
        et = ExtraTreesClassifier(
            n_estimators=150, max_depth=3, min_samples_leaf=15,
            max_features="sqrt", random_state=42, n_jobs=1,
        )
        et.fit(X_imp, y, sample_weight=u_weights)

    # Compute training score distribution for rank-stabilized soft gating
    p_tr_lr = lr.predict_proba(X_sc)[:, 1]
    p_tr_raw = ((1.0 - cfg.et_weight) * p_tr_lr + cfg.et_weight * et.predict_proba(X_imp)[:, 1]) if et is not None else p_tr_lr
    priors_tr = np.array([combo_priors.get(c, global_prior) for c in df_train["combo"]], dtype=float)
    p_tr_hat = (1.0 - cfg.shrinkage) * p_tr_raw + cfg.shrinkage * priors_tr
    tr_edge, _, _ = kelly_metrics(
        p_tr_hat,
        df_train["rr_target"].to_numpy(dtype=float),
        df_train["cost_in_r"].to_numpy(dtype=float),
        df_train["mkt_yz_vol_ratio"].to_numpy(dtype=float),
        kelly_mult=cfg.kelly_mult,
        vol_managed=cfg.vol_managed,
    )

    return dict(
        imp=imp, sc=sc, lr=lr, et=et,
        global_prior=global_prior, combo_priors=combo_priors,
        train_edges=np.sort(tr_edge),
    )


def predict_meta_decisions(
    model: dict,
    df_eval: pd.DataFrame,
    cfg: MetaConfig,
) -> pd.DataFrame:
    """Predict hierarchical shrunk probabilities, rank-stabilized gating, and Cost-Adjusted Kelly sizing."""
    out = df_eval.copy()
    if out.empty:
        return out
    X = extract_meta_features(out)
    X_imp = model["imp"].transform(X)
    X_sc = model["sc"].transform(X_imp)

    p_lr = model["lr"].predict_proba(X_sc)[:, 1]
    if model["et"] is not None:
        p_et = model["et"].predict_proba(X_imp)[:, 1]
        p_raw = (1.0 - cfg.et_weight) * p_lr + cfg.et_weight * p_et
    else:
        p_raw = p_lr

    priors = np.array([model["combo_priors"].get(c, model["global_prior"]) for c in out["combo"]], dtype=float)
    p_hat = (1.0 - cfg.shrinkage) * p_raw + cfg.shrinkage * priors

    exp_r, f_kelly, risk_mult = kelly_metrics(
        p_hat,
        out["rr_target"].to_numpy(dtype=float),
        out["cost_in_r"].to_numpy(dtype=float),
        out["mkt_yz_vol_ratio"].to_numpy(dtype=float),
        kelly_mult=cfg.kelly_mult,
        vol_managed=cfg.vol_managed,
    )

    # Rank percentile of expected edge relative to purged training distribution
    tr_edges = model["train_edges"]
    edge_rank = np.searchsorted(tr_edges, exp_r, side="right") / max(1, len(tr_edges))

    # Rank-stabilized gate: keep if positive edge OR above rank cutoff (prevents post-bear-year trade starvation)
    if cfg.rank_min > 0.0:
        keep_mask = (exp_r >= cfg.edge_min) | (edge_rank >= (1.0 - cfg.rank_min))
    else:
        keep_mask = exp_r >= cfg.edge_min

    # If Iter 4 portfolio risk_mult is already present, modulate smoothly around it; else apply Kelly x Vol
    if "risk_mult" in out.columns:
        base_rm = out["risk_mult"].to_numpy(dtype=float)
        kelly_adj = np.clip(0.70 + cfg.kelly_mult * f_kelly, 0.60, 1.45)
        final_mult = np.clip(base_rm * kelly_adj, 0.45, 1.70)
        unscaled_rs = out["rs_net"].to_numpy(dtype=float) / np.maximum(base_rm, 1e-6)
        unscaled_cost = out["position_cost"].to_numpy(dtype=float) / np.maximum(base_rm, 1e-6)
    else:
        final_mult = risk_mult
        unscaled_rs = out["rs_net"].to_numpy(dtype=float)
        unscaled_cost = out["position_cost"].to_numpy(dtype=float)

    out["p_raw"] = p_raw
    out["p_hat"] = p_hat
    out["exp_net_r"] = exp_r
    out["edge_rank"] = edge_rank
    out["kelly_frac"] = f_kelly
    out["risk_mult"] = final_mult
    out["meta_keep"] = keep_mask
    out["rs_net_unscaled"] = unscaled_rs
    out["rs_net"] = unscaled_rs * final_mult
    out["position_cost_unscaled"] = unscaled_cost
    out["position_cost"] = unscaled_cost * final_mult
    return out


def run_purged_walk_forward(
    df_all: pd.DataFrame,
    cfg: MetaConfig,
    val_years: Tuple[int, ...] = (2023, 2024, 2025),
) -> pd.DataFrame:
    """Expanding-year Purged & Embargoed Walk-Forward OOS predictions across val_years."""
    df = df_all[df_all["outcome"].isin(["win", "loss"])].sort_values("entry_time").reset_index(drop=True)
    oos_parts: List[pd.DataFrame] = []
    for yr in val_years:
        vs = pd.Timestamp(f"{yr}-01-01")
        ve = pd.Timestamp(f"{yr + 1}-01-01")
        tr_idx, va_idx = purged_train_indices(df, vs, ve, embargo_days=cfg.embargo_days)
        if len(tr_idx) < 25 or len(va_idx) == 0:
            continue
        df_tr = df.iloc[tr_idx]
        df_va = df.iloc[va_idx]
        if df_tr["outcome"].nunique() < 2:
            continue
        model = fit_meta_model(df_tr, cfg)
        pred_va = predict_meta_decisions(model, df_va, cfg)
        pred_va["wf_fold_year"] = yr
        pred_va["wf_train_n"] = len(df_tr)
        oos_parts.append(pred_va)
    if not oos_parts:
        return pd.DataFrame()
    return pd.concat(oos_parts, ignore_index=True)
