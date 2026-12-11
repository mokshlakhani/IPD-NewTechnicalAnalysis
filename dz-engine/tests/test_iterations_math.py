"""Unit tests for Iteration 2 & 3 math: Osler round-number cushion, Purged CV zero-overlap, Kelly & shrinkage."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from meta_model import META_FEATURES, MetaConfig, kelly_metrics, purged_train_indices, run_purged_walk_forward  # noqa: E402
from stats import simulate_portfolio  # noqa: E402
from zones import apply_osler_cushion  # noqa: E402


def test_osler_round_number_cushion():
    # Demand stop at 1001.0 with ATR=10 (step=50 -> 1000 is 0.10 ATR below stop): should nudge below 1000
    new_d, dist, nudged = apply_osler_cushion(1001.0, 10.0, "demand", near_atr=0.15, max_add_atr=0.25)
    assert nudged and new_d < 1000.0
    # Supply stop at 499.0 with ATR=10 (step=10 -> 500 is 0.10 ATR above stop): should nudge above 500
    new_s, dist_s, nudged_s = apply_osler_cushion(499.0, 10.0, "supply", near_atr=0.15, max_add_atr=0.25)
    assert nudged_s and new_s > 500.0
    # Far from round level: unchanged
    far_d, _, nudged_far = apply_osler_cushion(1025.0, 10.0, "demand", near_atr=0.15, max_add_atr=0.25)
    assert not nudged_far and far_d == 1025.0
    print("PASS test_osler_round_number_cushion")


def test_purged_cv_never_leaks_overlapping_trades():
    # Trade 0 enters Dec 2023 and exits Jan 10, 2024 (overlaps 2024 validation!): MUST be purged!
    # Trade 1 enters Dec 2023 and exits Dec 20, 2023 (outside 5d embargo before 2024-01-01): MUST stay!
    # Trade 2 enters Dec 28, 2023 and exits Dec 30, 2023 (inside 5d embargo before 2024-01-01): MUST be purged!
    df = pd.DataFrame({
        "entry_time": pd.to_datetime(["2023-12-10", "2023-12-10", "2023-12-28", "2024-01-05"]),
        "exit_time_eff": pd.to_datetime(["2024-01-10", "2023-12-20", "2023-12-30", "2024-01-15"]),
    })
    tr_idx, va_idx = purged_train_indices(df, pd.Timestamp("2024-01-01"), pd.Timestamp("2025-01-01"), embargo_days=5)
    assert list(tr_idx) == [1], f"expected only trade 1 in purged train, got {list(tr_idx)}"
    assert list(va_idx) == [3], f"expected only trade 3 in val, got {list(va_idx)}"
    print("PASS test_purged_cv_never_leaks_overlapping_trades")


def test_cost_adjusted_kelly_edge_and_vol_scaling():
    p_hat = np.array([0.45, 0.30])
    rr = np.array([2.0, 2.0])
    cost_r = np.array([0.10, 0.40])
    vol_r = np.array([0.8, 1.5])
    exp_r, f_k, mult = kelly_metrics(p_hat, rr, cost_r, vol_r, kelly_mult=2.0, vol_managed=True)
    # Row 0: 0.45*(1.90) - 0.55*(1.10) = 0.855 - 0.605 = +0.250 > 0
    assert abs(exp_r[0] - 0.250) < 1e-9 and f_k[0] > 0
    # Row 1: 0.30*(1.60) - 0.70*(1.40) = 0.48 - 0.98 = -0.50 < 0 -> kelly=0
    assert exp_r[1] < 0 and f_k[1] == 0.0
    # Calm market + positive edge gets larger size than turbulent negative edge
    assert mult[0] > mult[1]
    print("PASS test_cost_adjusted_kelly_edge_and_vol_scaling")


def test_portfolio_sector_cap_and_metrics():
    df = pd.DataFrame({
        "ticker": ["A.NS", "B.NS", "C.NS"],
        "sector": ["NIFTYIT", "NIFTYIT", "NIFTYIT"],
        "entry_time": pd.to_datetime(["2024-01-02 09:15", "2024-01-02 09:30", "2024-01-02 10:00"]),
        "fill_time": pd.to_datetime(["2024-01-02 09:15", "2024-01-02 09:30", "2024-01-02 10:00"]),
        "exit_time_eff": pd.to_datetime(["2024-01-10 15:00", "2024-01-10 15:00", "2024-01-10 15:00"]),
        "position_cost": [50_000.0, 50_000.0, 50_000.0],
        "rs_net": [1800.0, -1100.0, 1800.0],
    })
    p = simulate_portfolio(df, initial_capital=300_000.0, max_sector_concurrent=2, n_trials=5)
    assert p["taken"] == 2 and p["skipped_sector"] == 1
    assert abs(p["net_pnl"] - 700.0) < 1e-9
    print("PASS test_portfolio_sector_cap_and_metrics")


if __name__ == "__main__":
    test_osler_round_number_cushion()
    test_purged_cv_never_leaks_overlapping_trades()
    test_cost_adjusted_kelly_edge_and_vol_scaling()
    test_portfolio_sector_cap_and_metrics()
    print("\nAll Iteration 2 & 3 math tests passed!")
