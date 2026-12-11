"""Comprehensive unit tests for all 5 research iterations (JIT parity, Corwin-Schultz, breadth, Kaminski-Lo exits, uniqueness, hierarchical priors)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from breadth import lookup_lagged_breadth  # noqa: E402
from data import DEFAULT_FRAMES_DIR, load_raw_frame  # noqa: E402
from fast_kernels import dynamic_replay_scan_jit  # noqa: E402
from meta_model import MetaConfig, compute_sample_uniqueness, fit_meta_model, predict_meta_decisions  # noqa: E402
from microstructure import corwin_schultz_spread, garman_klass_vol  # noqa: E402
from portfolio import apply_iteration4_risk_budget  # noqa: E402
from zones import LTF_ENTRY_CONFIG, detect_zones, make_v2_config  # noqa: E402


def test_numba_jit_matches_pure_numpy():
    df = load_raw_frame("SUNPHARMA.NS", "15m", frames_dir=DEFAULT_FRAMES_DIR)
    assert not df.empty
    cfg = make_v2_config(LTF_ENTRY_CONFIG, "ltf", "dit15", distal_buffer_atr=0.2, compat_mode=False, pre_breakout_atr=True, osler_cushion=True)
    zj = detect_zones(df, config=cfg, use_jit=True)
    zn = detect_zones(df, config=cfg, use_jit=False)
    assert len(zj) == len(zn) and len(zj) > 10
    for a, b in zip(zj, zn):
        assert a.type == b.type
        assert abs(a.proximal_line - b.proximal_line) < 1e-9
        assert abs(a.distal_line - b.distal_line) < 1e-9
        assert a.tested_at_index == b.tested_at_index
    print(f"PASS test_numba_jit_matches_pure_numpy ({len(zj)} zones exact)")


def test_corwin_schultz_recovers_spread_and_nonnegative():
    # Synthetic wide-spread vs tight-spread series without overnight jumps
    n = 60
    rng = np.random.default_rng(10)
    mid = 100.0 + np.cumsum(rng.normal(0.0, 0.2, n))
    # Wide effective 2% bounce vs tight 0.1% bounce
    h_wide = mid * 1.015
    l_wide = mid * 0.985
    c_wide = mid
    s_wide = corwin_schultz_spread(h_wide, l_wide, c_wide, window=10, overnight_adjust=False)

    h_tight = mid * 1.001
    l_tight = mid * 0.999
    s_tight = corwin_schultz_spread(h_tight, l_tight, c_wide, window=10, overnight_adjust=False)

    assert np.all(s_wide >= 0.0) and np.all(s_tight >= 0.0)
    assert s_wide[-1] > s_tight[-1] * 3.0
    gk = garman_klass_vol(mid, h_wide, l_wide, c_wide)
    assert np.all(gk >= 0.0)
    print(f"PASS test_corwin_schultz (wide={s_wide[-1]:.4f} vs tight={s_tight[-1]:.4f})")


def test_breadth_strict_t_minus_1_no_lookahead():
    dates = pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03"])
    bdf = pd.DataFrame({
        "breadth_50dma": [0.70, 0.72, 0.10],  # crash happens at close of Jan 3
        "breadth_20d_hl": [0.2, 0.2, -0.5],
        "cs_dispersion_20d": [0.05, 0.05, 0.12],
        "barroso_vol_126": [0.15, 0.15, 0.30],
        "barroso_vol_ratio": [1.0, 1.0, 2.0],
        "dm_crash_flag": [0.0, 0.0, 1.0],
        "nifty_dd_252": [-0.02, -0.02, -0.15],
    }, index=dates)
    # Entry on Jan 3 MUST see Jan 2 (0.72, dm_crash=0.0), NOT Jan 3 close (0.10, dm_crash=1.0)!
    sig_jan3 = lookup_lagged_breadth(bdf, pd.Timestamp("2025-01-03"))
    assert abs(sig_jan3["breadth_50dma"] - 0.72) < 1e-9 and sig_jan3["dm_crash_flag"] == 0.0
    sig_jan4 = lookup_lagged_breadth(bdf, pd.Timestamp("2025-01-04"))
    assert abs(sig_jan4["breadth_50dma"] - 0.10) < 1e-9 and sig_jan4["dm_crash_flag"] == 1.0
    print("PASS test_breadth_strict_t_minus_1_no_lookahead")


def test_kaminski_lo_breakeven_and_scaleout_jit():
    # Bar 0: fills entry=100 (stop=95, target=110)
    # Bar 1: rallies to 107 (triggers 1.25R=106.25 BE lock at 100.25=+0.05R)
    # Bar 2: dips to 99 (hits new BE stop 100.25 -> exits at +0.05R instead of hitting 95 later)
    o = np.array([101.0, 102.0, 103.0], dtype=np.float64)
    h = np.array([102.0, 107.0, 103.0], dtype=np.float64)
    l = np.array([99.5, 101.0, 99.0], dtype=np.float64)
    c = np.array([101.5, 106.0, 99.5], dtype=np.float64)
    code, fi, fpx, ei, epx, rr, gf = dynamic_replay_scan_jit(
        o, h, l, c, 0, 3, True, 100.0, 95.0, 110.0,
        1.25, 0.05, 0.0, 0.5, 0, 0.0,
    )
    assert code == 1 and abs(rr - 0.05) < 1e-9 and ei == 2
    print("PASS test_kaminski_lo_breakeven_and_scaleout_jit")


def test_sample_uniqueness_concurrency():
    # Trade 0 & 1 completely overlap over 5 days -> concurrency=2, each unnormalized u=0.5.
    # Trade 2 is isolated for 5 days -> concurrency=1, unnormalized u=1.0.
    # Normalized weights must give Trade 2 exactly 2x the weight of Trade 0 or 1!
    df = pd.DataFrame({
        "entry_time": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-02-01"]),
        "exit_time_eff": pd.to_datetime(["2024-01-05", "2024-01-05", "2024-02-05"]),
    })
    u = compute_sample_uniqueness(df)
    assert abs(u[0] - u[1]) < 1e-9
    assert abs(u[2] / u[0] - 2.0) < 1e-9
    print(f"PASS test_sample_uniqueness_concurrency (weights={u.round(3)})")


def test_hierarchical_priors_and_iter4_budget():
    df = pd.DataFrame({
        "combo": ["MIT"] * 20 + ["DIT15"] * 20 + ["WIT"] * 20,
        "entry_time": pd.date_range("2022-01-01", periods=60, freq="7D"),
        "exit_time_eff": pd.date_range("2022-01-05", periods=60, freq="7D"),
        "outcome": ["win"] * 12 + ["loss"] * 8 + ["win"] * 6 + ["loss"] * 14 + ["win"] * 10 + ["loss"] * 10,
        "r_net": [2.8] * 12 + [-1.0] * 8 + [1.7] * 6 + [-1.3] * 14 + [1.8] * 10 + [-1.1] * 10,
        "cost_in_r": [0.1] * 60,
        "rr_target": [3.0] * 20 + [2.0] * 40,
        "yz_impulse_z": np.linspace(1.0, 3.0, 60),
        "yz_coil_ratio": np.linspace(0.4, 1.0, 60),
        "htf_yz_impulse_z": np.ones(60) * 1.5,
        "htf_base_to_leg": np.ones(60) * 0.5,
        "ltf_base_to_leg": np.ones(60) * 0.4,
        "ltf_base_count": np.ones(60) * 3,
        "overlap_frac": np.ones(60) * 0.6,
        "ltf_strength": np.ones(60) * 2,
        "zone_age_bars": np.ones(60) * 5,
        "trend_aligned": np.ones(60),
        "trend_vr4": np.ones(60) * 1.1,
        "mkt_yz_vol_ratio": np.ones(60),
        "barroso_vol_ratio": np.concatenate([np.ones(30) * 0.8, np.ones(30) * 1.5]),
        "dm_crash_flag": np.concatenate([np.zeros(30), np.ones(30)]),
        "breadth_50dma": np.concatenate([np.ones(30) * 0.6, np.ones(30) * 0.2]),
        "dir_mkt_tsmom": np.concatenate([np.ones(30) * 0.4, np.ones(30) * -0.4]),
        "dir_sector_rel_63": np.zeros(60),
        "is_demand": np.ones(60, dtype=int),
        "rs_net": np.ones(60) * 1000.0,
        "position_cost": np.ones(60) * 50000.0,
    })
    b_df = apply_iteration4_risk_budget(df)
    assert b_df["risk_mult"].iloc[0] > b_df["risk_mult"].iloc[-1]
    cfg = MetaConfig(c_reg=0.05, use_uniqueness_weights=True, use_ensemble=True)
    m = fit_meta_model(df, cfg)
    assert m["combo_priors"]["MIT"] > m["combo_priors"]["DIT15"]
    pred = predict_meta_decisions(m, df.iloc[:5], cfg)
    assert len(pred) == 5 and "p_hat" in pred.columns
    print("PASS test_hierarchical_priors_and_iter4_budget")


if __name__ == "__main__":
    test_numba_jit_matches_pure_numpy()
    test_corwin_schultz_recovers_spread_and_nonnegative()
    test_breadth_strict_t_minus_1_no_lookahead()
    test_kaminski_lo_breakeven_and_scaleout_jit()
    test_sample_uniqueness_concurrency()
    test_hierarchical_priors_and_iter4_budget()
    print("\nAll 5-iteration math & kernel tests passed!")
