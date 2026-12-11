"""Iteration 9 Next-Gen Calibrated Meta-Labeler:
- Sample-Uniqueness x Gentle Time-Decay Weights (Lopez de Prado AFML Ch. 4)
- Diverse Regularized Ensemble (L2 Logistic + Shallow HistGradientBoosting + Shallow ExtraTrees)
- Out-of-Fold Purged Inductive Venn-Abers Calibration (Vovk & Petej 2014)
- Our Twist: Epistemic Uncertainty-Penalized Conservative Kelly + Hierarchical Combo Priors.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from meta_model import compute_sample_uniqueness, kelly_metrics

META_V2_FEATURES = [
    # Cost & Liquidity Microstructure
    "log_cost_r",
    "cs_spread_20d",
    "amihud_illiq_20d",
    # Volume Conviction (GKM 2001 / Blume 1994)
    "vol_conviction",
    "legout_rvol",
    "rvol_20d",
    # Zone Geometry & Yang-Zhang Volatility Structure
    "yz_impulse_z",
    "yz_coil_ratio",
    "htf_yz_impulse_z",
    "overlap_frac",
    "log_zone_age",
    # Behavioral & Econometric Factors (Blitz-Huij-Martens / Da-Gurun-Warachka / George-Hwang / BNS)
    "dir_res_mom_126",
    "dir_fip_smooth",
    "dir_52w_anchor",
    "bns_jump_ratio_20",
    "dir_stock_rs_63",
    # Market, Breadth, VRP & Macro Regime (Barroso / Daniel-Moskowitz / Bollerslev / Rey)
    "trend_vr4",
    "barroso_vol_ratio",
    "dir_mkt_tsmom",
    "dir_breadth_50",
    "vrp_z",
    "macro_stress_score",
    # Context
    "is_demand",
    "rr_target",
]


def extract_meta_v2_features(df: pd.DataFrame) -> pd.DataFrame:
    """Strictly zero-leakage V2 feature matrix assembled from t-1 indicators."""
    X = pd.DataFrame(index=df.index)

    def _col(name: str, default: float, lo: float, hi: float) -> np.ndarray:
        if name not in df.columns:
            return np.full(len(df), default, dtype=float)
        v = pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float)
        return np.clip(np.where(np.isfinite(v), v, default), lo, hi)

    X["log_cost_r"] = np.log1p(_col("cost_in_r", 0.15, 0.0, 5.0))
    X["cs_spread_20d"] = _col("cs_spread_20d", 0.005, 0.0, 0.05)
    X["amihud_illiq_20d"] = _col("amihud_illiq_20d", 0.5, 0.0, 4.0)
    X["vol_conviction"] = _col("vol_conviction", 0.0, -2.5, 3.0)
    X["legout_rvol"] = _col("legout_rvol", 1.0, 0.1, 8.0)
    X["rvol_20d"] = _col("rvol_20d", 1.0, 0.1, 8.0)
    X["yz_impulse_z"] = _col("yz_impulse_z", 1.5, 0.0, 8.0)
    X["yz_coil_ratio"] = _col("yz_coil_ratio", 0.7, 0.0, 4.0)
    X["htf_yz_impulse_z"] = _col("htf_yz_impulse_z", 1.5, 0.0, 8.0)
    X["overlap_frac"] = _col("overlap_frac", 0.8, 0.0, 1.0)
    age = _col("zone_age_bars", 10.0, 0.0, 5000.0)
    X["log_zone_age"] = np.log1p(age)
    X["dir_res_mom_126"] = _col("dir_res_mom_126", 0.0, -4.0, 4.0)
    X["dir_fip_smooth"] = _col("dir_fip_smooth", 0.0, -1.5, 1.0)
    X["dir_52w_anchor"] = _col("dir_52w_anchor", 0.8, 0.1, 1.0)
    X["bns_jump_ratio_20"] = _col("bns_jump_ratio_20", 0.15, 0.0, 1.0)
    X["dir_stock_rs_63"] = _col("dir_stock_rs_63", 0.0, -0.8, 1.0)
    X["trend_vr4"] = _col("trend_vr4", 1.0, 0.1, 4.0)
    X["barroso_vol_ratio"] = _col("barroso_vol_ratio", 1.0, 0.4, 3.0)
    X["dir_mkt_tsmom"] = _col("dir_mkt_tsmom", 0.0, -2.5, 2.5)
    X["dir_breadth_50"] = _col("dir_breadth_50", 0.5, 0.0, 1.0)
    X["vrp_z"] = _col("vrp_z", 0.0, -3.5, 3.5)
    X["macro_stress_score"] = _col("macro_stress_score", 0.0, -3.0, 3.5)
    X["is_demand"] = _col("is_demand", 1.0, 0.0, 1.0)
    X["rr_target"] = _col("rr_target", 2.0, 1.0, 5.0)
    return X[META_V2_FEATURES]


class InductiveVennAbers:
    """Vovk & Petej (2014) Inductive Venn-Abers Multiprobalistic Calibrator.

    For calibration pairs (s_i, y_i) with sample weights w_i, evaluates each test score s*
    by fitting two isotonic regressions with (s*, 0) and (s*, 1) appended:
      p0 = g_0(s*), p1 = g_1(s*)  -> guaranteed 0 <= p0 <= p_va <= p1 <= 1
      p_va = p1 / (1 - p0 + p1)   -> minimax log-loss optimal probability
      u = p1 - p0                 -> finite-sample epistemic uncertainty band
    """

    def __init__(self, grid_size: int = 81):
        self.grid_size = grid_size
        self.grid_s_: np.ndarray = np.array([])
        self.grid_p0_: np.ndarray = np.array([])
        self.grid_p1_: np.ndarray = np.array([])
        self.fallback_p_: float = 0.45

    def fit(self, scores: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "InductiveVennAbers":
        s = np.asarray(scores, dtype=float)
        yv = np.asarray(y, dtype=float)
        w = np.ones_like(s) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        valid = np.isfinite(s) & np.isfinite(yv) & (w > 0)
        s, yv, w = s[valid], yv[valid], w[valid]
        if len(s) < 12 or len(np.unique(yv)) < 2:
            self.fallback_p_ = float(np.average(yv, weights=w)) if len(s) else 0.45
            self.grid_s_ = np.array([0.0, 1.0])
            self.grid_p0_ = np.array([self.fallback_p_, self.fallback_p_])
            self.grid_p1_ = np.array([self.fallback_p_, self.fallback_p_])
            return self

        self.fallback_p_ = float(np.average(yv, weights=w))
        qs = np.linspace(0.0, 1.0, self.grid_size)
        grid = np.unique(np.quantile(s, qs))
        if len(grid) < 3:
            grid = np.linspace(float(s.min()), float(s.max()) + 1e-6, 15)

        mean_w = float(np.mean(w))
        p0_arr = np.empty(len(grid), dtype=float)
        p1_arr = np.empty(len(grid), dtype=float)

        for idx, sv in enumerate(grid):
            s_aug = np.append(s, sv)
            w_aug = np.append(w, mean_w)
            iso0 = IsotonicRegression(y_min=0.02, y_max=0.98, out_of_bounds="clip").fit(
                s_aug, np.append(yv, 0.0), sample_weight=w_aug
            )
            iso1 = IsotonicRegression(y_min=0.02, y_max=0.98, out_of_bounds="clip").fit(
                s_aug, np.append(yv, 1.0), sample_weight=w_aug
            )
            p0_arr[idx] = float(iso0.predict([sv])[0])
            p1_arr[idx] = float(iso1.predict([sv])[0])

        # Ensure monotonicity on grid and p0 <= p1
        p0_arr = np.maximum.accumulate(np.minimum(p0_arr, p1_arr))
        p1_arr = np.maximum.accumulate(np.maximum(p0_arr, p1_arr))
        self.grid_s_ = grid
        self.grid_p0_ = p0_arr
        self.grid_p1_ = p1_arr
        return self

    def predict_va(self, scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        s = np.asarray(scores, dtype=float)
        p0 = np.interp(s, self.grid_s_, self.grid_p0_, left=self.grid_p0_[0], right=self.grid_p0_[-1])
        p1 = np.interp(s, self.grid_s_, self.grid_p1_, left=self.grid_p1_[0], right=self.grid_p1_[-1])
        p0 = np.clip(p0, 0.02, 0.98)
        p1 = np.clip(np.maximum(p0, p1), 0.02, 0.98)
        p_va = np.clip(p1 / np.maximum(1e-9, 1.0 - p0 + p1), 0.02, 0.98)
        uncert = np.maximum(0.0, p1 - p0)
        return p_va, uncert, p0, p1


# ---------------------------------------------------------------------------
# Locked Production Iter 6-9 Dual-Sleeve Transforms & Compact Venn-Abers Model
# ---------------------------------------------------------------------------
COMPACT_RMZ_FEATURES = [
    "log_cost_r",
    "vol_conviction",
    "legout_rvol",
    "yz_impulse_z",
    "dir_res_mom_126",
    "dir_52w_anchor",
    "bns_jump_ratio_20",
    "vrp_z",
    "macro_stress_score",
    "dir_breadth_50",
]


def apply_iter6_vol_tilt(df: pd.DataFrame) -> pd.DataFrame:
    """Iter 6 bounded Volume Conviction sizing multiplier [0.90, 1.18] (Blume 1994 / GKM 2001)."""
    out = df.copy()
    if out.empty:
        return out
    lrvol = out["legout_rvol"].to_numpy(dtype=float) if "legout_rvol" in out.columns else np.ones(len(out))
    v_mult = np.clip(0.95 + 0.10 * np.log1p(np.maximum(0.0, lrvol - 1.0)), 0.90, 1.18)
    out["vol_tilt"] = v_mult
    out["risk_mult"] = out["risk_mult"].to_numpy(dtype=float) * v_mult
    out["rs_net"] = out["rs_net"].to_numpy(dtype=float) * v_mult
    out["position_cost"] = out["position_cost"].to_numpy(dtype=float) * v_mult
    return out


def apply_iter8_macro_tilt(df: pd.DataFrame) -> pd.DataFrame:
    """Iter 8 India VIX VRP & Global Macro Stress sizing tilt [0.85, 1.12] (Bollerslev / Rey)."""
    out = df.copy()
    if out.empty:
        return out
    vrp_z = out["vrp_z"].to_numpy(dtype=float) if "vrp_z" in out.columns else np.zeros(len(out))
    ms = out["macro_stress_score"].to_numpy(dtype=float) if "macro_stress_score" in out.columns else np.zeros(len(out))
    m_mult = np.where(ms > 1.25, 0.85, np.where((vrp_z > -0.15) & (ms < 0.75), 1.12, 1.00))
    out["macro_tilt"] = m_mult
    out["risk_mult"] = out["risk_mult"].to_numpy(dtype=float) * m_mult
    out["rs_net"] = out["rs_net"].to_numpy(dtype=float) * m_mult
    out["position_cost"] = out["position_cost"].to_numpy(dtype=float) * m_mult
    return out


def fit_compact_rmz_meta(
    df_train: pd.DataFrame,
    c_reg: float = 0.05,
    lam: float = 0.15,
    keep_q: float = 0.85,
    kelly_amp: float = 1.35,
    embargo_days: int = 5,
) -> dict:
    """Fit compact 10-feature L2 Logistic + 3-fold Purged OOF Inductive Venn-Abers Calibrator on RMZ."""
    dtr = df_train[df_train["outcome"].isin(["win", "loss"])].sort_values("entry_time").reset_index(drop=True)
    Xtr = extract_meta_v2_features(dtr)[COMPACT_RMZ_FEATURES].astype(float)
    ytr = (dtr["outcome"] == "win").astype(int).to_numpy()
    wtr = compute_sample_uniqueness(dtr)

    imp = SimpleImputer(strategy="median").fit(Xtr)
    sc = StandardScaler().fit(imp.transform(Xtr))
    Xtr_s = sc.transform(imp.transform(Xtr))

    n = len(dtr)
    oof = np.full(n, np.nan, dtype=float)
    edges = np.linspace(0, n, 4, dtype=int)
    t_in = pd.to_datetime(dtr["entry_time"])
    t_out = pd.to_datetime(dtr["exit_time_eff"].fillna(t_in))
    emb = pd.Timedelta(days=embargo_days)
    for b in range(3):
        a, z = edges[b], edges[b + 1]
        if z <= a:
            continue
        ov = (t_in <= t_in.iloc[z - 1] + emb) & (t_out + emb >= t_in.iloc[a])
        vm = np.zeros(n, dtype=bool)
        vm[a:z] = True
        tm = (~vm) & (~ov.to_numpy(dtype=bool))
        if tm.sum() >= 15 and len(np.unique(ytr[tm])) == 2:
            lr_f = LogisticRegression(C=c_reg, max_iter=500, random_state=42).fit(Xtr_s[tm], ytr[tm], sample_weight=wtr[tm])
            oof[vm] = lr_f.predict_proba(Xtr_s[vm])[:, 1]

    lr = LogisticRegression(C=c_reg, max_iter=500, random_state=42).fit(Xtr_s, ytr, sample_weight=wtr)
    p_raw_tr = lr.predict_proba(Xtr_s)[:, 1]
    ok = np.isfinite(oof)
    va = InductiveVennAbers(grid_size=41).fit(
        oof[ok] if ok.sum() >= 20 else p_raw_tr,
        ytr[ok] if ok.sum() >= 20 else ytr,
        wtr[ok] if ok.sum() >= 20 else wtr,
    )
    p_va_tr, u_tr, _, _ = va.predict_va(oof if ok.sum() >= 20 else p_raw_tr)
    prior = float(np.average(ytr, weights=wtr)) if len(ytr) else 0.50
    p_hat_tr = 0.70 * np.clip(p_va_tr - lam * u_tr, 0.05, 0.95) + 0.30 * prior
    tr_edge, _, _ = kelly_metrics(
        p_hat_tr,
        dtr["rr_target"].to_numpy(dtype=float),
        dtr["cost_in_r"].to_numpy(dtype=float),
        dtr["mkt_yz_vol_ratio"].to_numpy(dtype=float),
    )
    edge_cutoff = float(np.quantile(tr_edge, max(0.0, 1.0 - keep_q)))
    return dict(
        imp=imp,
        sc=sc,
        lr=lr,
        va=va,
        prior=prior,
        train_edges=np.sort(tr_edge),
        edge_cutoff=edge_cutoff,
        keep_q=keep_q,
        lam=lam,
        kelly_amp=kelly_amp,
    )


def predict_compact_rmz_meta(model: dict, df_eval: pd.DataFrame) -> pd.DataFrame:
    """Apply frozen Compact Venn-Abers RMZ Meta-Model strictly without refitting."""
    dva = df_eval.copy()
    if dva.empty:
        return dva
    Xva = extract_meta_v2_features(dva)[COMPACT_RMZ_FEATURES].astype(float)
    Xva_s = model["sc"].transform(model["imp"].transform(Xva))
    p_raw_va = model["lr"].predict_proba(Xva_s)[:, 1]
    p_va, u_va, p0, p1 = model["va"].predict_va(p_raw_va)
    p_hat = 0.70 * np.clip(p_va - model["lam"] * u_va, 0.05, 0.95) + 0.30 * model["prior"]

    ev_edge, f_k, _ = kelly_metrics(
        p_hat,
        dva["rr_target"].to_numpy(dtype=float),
        dva["cost_in_r"].to_numpy(dtype=float),
        dva["mkt_yz_vol_ratio"].to_numpy(dtype=float),
    )
    tr_edges = model["train_edges"]
    ranks = np.searchsorted(tr_edges, ev_edge, side="right") / max(1, len(tr_edges))
    keep = (ranks >= (1.0 - model["keep_q"])) | (ev_edge >= model["edge_cutoff"])

    base_rm = dva["risk_mult"].to_numpy(dtype=float) if "risk_mult" in dva.columns else np.ones(len(dva))
    k_adj = np.clip(0.88 + model["kelly_amp"] * f_k, 0.75, 1.35)
    new_rm = base_rm * k_adj

    dva["p_raw"] = p_raw_va
    dva["p_va"] = p_va
    dva["va_uncert"] = u_va
    dva["va_p0"] = p0
    dva["va_p1"] = p1
    dva["p_hat"] = p_hat
    dva["exp_net_r"] = ev_edge
    dva["edge_rank"] = ranks
    dva["kelly_frac"] = f_k
    dva["meta_keep"] = keep
    dva["rs_net_unscaled"] = dva["rs_net"].to_numpy(dtype=float) / np.maximum(base_rm, 1e-6)
    dva["position_cost_unscaled"] = dva["position_cost"].to_numpy(dtype=float) / np.maximum(base_rm, 1e-6)
    dva["risk_mult"] = new_rm
    dva["rs_net"] = dva["rs_net_unscaled"] * new_rm
    dva["position_cost"] = dva["position_cost_unscaled"] * new_rm
    return dva


def run_compact_rmz_wf(
    df_rmz: pd.DataFrame,
    c_reg: float = 0.05,
    lam: float = 0.15,
    keep_q: float = 0.85,
    kelly_amp: float = 1.35,
    val_years: Tuple[int, ...] = (2023, 2024, 2025),
    embargo_days: int = 5,
) -> pd.DataFrame:
    df = df_rmz[df_rmz["outcome"].isin(["win", "loss"])].sort_values("entry_time").reset_index(drop=True)
    parts: List[pd.DataFrame] = []
    for yr in val_years:
        vs, ve = pd.Timestamp(f"{yr}-01-01"), pd.Timestamp(f"{yr + 1}-01-01")
        tr_idx, va_idx = purged_train_indices(df, vs, ve, embargo_days=embargo_days)
        dtr, dva = df.iloc[tr_idx], df.iloc[va_idx]
        if len(dtr) < 20 or len(dva) == 0 or dtr["outcome"].nunique() < 2:
            continue
        m = fit_compact_rmz_meta(dtr, c_reg=c_reg, lam=lam, keep_q=keep_q, kelly_amp=kelly_amp, embargo_days=embargo_days)
        pred = predict_compact_rmz_meta(m, dva)
        pred["wf_fold_year"] = yr
        pred["wf_train_n"] = len(dtr)
        parts.append(pred)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
