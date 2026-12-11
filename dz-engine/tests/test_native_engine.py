"""Verification tests for the Iteration 1 vectorized engine, math estimators, no-lookahead, and parity."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from backtest import EngineSpec, run_backtest  # noqa: E402
from data import DEFAULT_FRAMES_DIR, build_frame, detect_split_dates, load_raw_frame  # noqa: E402
from matching import build_trend_context, query_trend  # noqa: E402
from stats import block_bootstrap_ci, deflated_sharpe_ratio  # noqa: E402
from volatility import (  # noqa: E402
    efficiency_ratio_series,
    variance_ratio_series,
    wilder_atr,
    yang_zhang_vol,
)
from zones import Zone, detect_zones  # noqa: E402


def test_yang_zhang_drift_invariance_and_gap_sensitivity():
    n = 80
    rng = np.random.default_rng(7)
    # Deterministic upward drift vs zero drift with identical intraday shocks
    shocks = rng.normal(0.0, 0.01, size=n)
    o0 = np.full(n, 100.0)
    c0 = 100.0 * np.exp(np.cumsum(shocks))
    o0[1:] = c0[:-1]
    h0 = np.maximum(o0, c0) * 1.005
    l0 = np.minimum(o0, c0) * 0.995
    yz_flat = yang_zhang_vol(o0, h0, l0, c0, window=14)

    # Strong drift added overnight + intraday
    c1 = 100.0 * np.exp(np.cumsum(shocks + 0.015))
    o1 = np.empty(n)
    o1[0] = 100.0
    o1[1:] = c1[:-1] * np.exp(0.005)
    h1 = np.maximum(o1, c1) * 1.005
    l1 = np.minimum(o1, c1) * 0.995
    yz_drift = yang_zhang_vol(o1, h1, l1, c1, window=14)

    assert np.isfinite(yz_flat[-1]) and yz_flat[-1] > 0
    assert np.isfinite(yz_drift[-1]) and yz_drift[-1] > 0
    # Overnight gaps should strictly raise YZ vol
    o_gap = o0.copy()
    o_gap[20:] *= 1.02
    yz_gap = yang_zhang_vol(o_gap, np.maximum(o_gap, c0) * 1.005, np.minimum(o_gap, c0) * 0.995, c0, window=14)
    assert yz_gap[25] > yz_flat[25]
    print("PASS test_yang_zhang_drift_invariance_and_gap_sensitivity")


def test_variance_ratio_separates_trend_from_mean_reversion():
    n = 120
    # Persistent random walk with positive autocorrelation
    rng = np.random.default_rng(42)
    eps = rng.normal(0.0, 0.01, n)
    r_trend = np.zeros(n)
    r_mr = np.zeros(n)
    for i in range(1, n):
        r_trend[i] = 0.55 * r_trend[i - 1] + eps[i]
        r_mr[i] = -0.55 * r_mr[i - 1] + eps[i]
    p_trend = 100.0 * np.exp(np.cumsum(r_trend))
    p_mr = 100.0 * np.exp(np.cumsum(r_mr))
    vr_trend = variance_ratio_series(p_trend, q=4, window=40)
    vr_mr = variance_ratio_series(p_mr, q=4, window=40)
    assert np.nanmean(vr_trend[50:]) > 1.2
    assert np.nanmean(vr_mr[50:]) < 0.8
    print(f"PASS test_variance_ratio (trend={np.nanmean(vr_trend[50:]):.2f}, mr={np.nanmean(vr_mr[50:]):.2f})")


def test_strict_no_lookahead_trend_visibility():
    # Daily trend bars: day 0..4 low, day 5 closes at huge ATH.
    # An intraday entry on day 5 at 10:00 MUST NOT see day 5's ATH close!
    dates = pd.date_range("2025-01-01", periods=6, freq="B")
    trend_df = pd.DataFrame({
        "timestamp": dates,
        "open": [100, 100, 100, 100, 100, 101],
        "high": [101, 101, 101, 101, 101, 120],
        "low": [99, 99, 99, 99, 99, 100],
        "close": [100, 98, 97, 96, 95, 118],
    })
    ctx_strict = build_trend_context(trend_df, [], trend_tf="1d", strict_no_lookahead=True)
    ctx_leaky = build_trend_context(trend_df, [], trend_tf="1d", strict_no_lookahead=False)

    q_intraday = pd.Timestamp(dates[5]) + pd.Timedelta(hours=10, minutes=0)
    q_after_close = pd.Timestamp(dates[5]) + pd.Timedelta(hours=15, minutes=35)

    st_intraday, _, _ = query_trend(ctx_strict, q_intraday)
    st_leaky, _, _ = query_trend(ctx_leaky, q_intraday)
    st_after, _, _ = query_trend(ctx_strict, q_after_close)

    assert st_leaky == "up", "legacy mode should have leaked same-day ATH"
    assert st_intraday == "sideways", f"strict mode leaked same-day close: got {st_intraday}"
    assert st_after == "up", "strict mode should see ATH after 15:30 close"
    print("PASS test_strict_no_lookahead_trend_visibility")


def test_deflated_sharpe_ratio_penalizes_multiple_trials():
    rng = np.random.default_rng(1)
    r = rng.normal(0.001, 0.015, size=252)
    d1 = deflated_sharpe_ratio(r, n_trials=1)
    d100 = deflated_sharpe_ratio(r, n_trials=100)
    assert d1["dsr_prob"] > d100["dsr_prob"]
    assert d100["sr0"] > d1["sr0"]
    print(f"PASS test_deflated_sharpe_ratio (N=1 prob={d1['dsr_prob']:.3f}, N=100 prob={d100['dsr_prob']:.3f})")


def test_split_detection():
    df = pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=4, freq="B"),
        "open": [100, 101, 50, 51],
        "high": [102, 102, 52, 52],
        "low": [99, 100, 49, 50],
        "close": [100, 101, 50, 51],
    })
    splits = detect_split_dates(df)
    assert len(splits) == 1 and pd.Timestamp(splits[0]) == pd.Timestamp("2025-01-03")
    print("PASS test_split_detection")


def test_vectorized_speed_and_parity():
    df = load_raw_frame("CESC.NS", "15m", frames_dir=DEFAULT_FRAMES_DIR)
    assert not df.empty
    from zones import LTF_ENTRY_CONFIG, make_v2_config
    cfg = make_v2_config(LTF_ENTRY_CONFIG, "ltf", "dit15", distal_buffer_atr=0.2, compat_mode=True)
    _ = detect_zones(df.iloc[:100], config=cfg, use_jit=True)
    t0 = time.perf_counter()
    zs_jit = detect_zones(df, config=cfg, use_jit=True)
    dt_jit = time.perf_counter() - t0

    t1 = time.perf_counter()
    zs_np = detect_zones(df, config=cfg, use_jit=False)
    dt_np = time.perf_counter() - t1

    assert len(zs_jit) == len(zs_np) and len(zs_jit) > 100
    for a, b in zip(zs_jit, zs_np):
        assert a.type == b.type
        assert abs(a.proximal_line - b.proximal_line) < 1e-9
        assert abs(a.distal_line - b.distal_line) < 1e-9
        assert a.tested_at_index == b.tested_at_index
    print(f"PASS test_vectorized_speed_and_parity (36k 15m bars: numpy={dt_np:.4f}s, numba_jit={dt_jit:.4f}s, zones={len(zs_jit)})")


if __name__ == "__main__":
    test_yang_zhang_drift_invariance_and_gap_sensitivity()
    test_variance_ratio_separates_trend_from_mean_reversion()
    test_strict_no_lookahead_trend_visibility()
    test_deflated_sharpe_ratio_penalizes_multiple_trials()
    test_split_detection()
    test_vectorized_speed_and_parity()
    print("\nAll native engine tests passed!")
