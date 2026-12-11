"""Unit, strict zero-lookahead, and mathematical invariant tests for Iterations 6-10 modules."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from exits import daily_replay_conservative  # noqa: E402
from factors import (  # noqa: E402
    compute_52w_anchors,
    compute_bns_jump_ratio,
    compute_fip_id_series,
    compute_residual_momentum_series,
    lookup_lagged_factors,
)
from macro_regime import build_or_load_macro_regime, lookup_lagged_macro  # noqa: E402
from meta_model_v2 import InductiveVennAbers  # noqa: E402
from portfolio_v2 import PortfolioV2Config, grossman_zhou_surplus, simulate_portfolio_v2  # noqa: E402
from volume_micro import compute_amihud_20d, compute_rvol_20d, compute_zone_volume_conviction, lookup_lagged_volume  # noqa: E402


class TestIterations6To10Math(unittest.TestCase):
    def test_amihud_and_rvol_no_lookahead(self):
        dates = pd.bdate_range("2024-01-01", periods=50)
        close = np.linspace(100.0, 120.0, 50)
        vol = np.full(50, 1_000_000.0)
        vol[30:] = 99_000_000.0  # massive future jump on index 30+
        close[30:] = 200.0

        rv_full = compute_rvol_20d(vol, window=20)
        am_full = compute_amihud_20d(close, vol, window=20)

        p_full = {
            "T": {
                "dates": dates.to_numpy(dtype="datetime64[ns]"),
                "vol": vol,
                "rvol20": rv_full,
                "amihud20": am_full,
            }
        }
        rv_trunc = compute_rvol_20d(vol[:30], window=20)
        am_trunc = compute_amihud_20d(close[:30], vol[:30], window=20)
        p_trunc = {
            "T": {
                "dates": dates[:30].to_numpy(dtype="datetime64[ns]"),
                "vol": vol[:30],
                "rvol20": rv_trunc,
                "amihud20": am_trunc,
            }
        }
        entry_day = dates[30]
        self.assertEqual(lookup_lagged_volume(p_full, "T", entry_day), lookup_lagged_volume(p_trunc, "T", entry_day))

        b_d, l_r, conv = compute_zone_volume_conviction(
            dates.to_numpy(dtype="datetime64[ns]"), vol, rv_full,
            dates[15], dates[18], dates[20], dates[21], entry_day,
        )
        self.assertTrue(np.isfinite(b_d) and np.isfinite(l_r) and np.isfinite(conv))

    def test_residual_momentum_orthogonality_and_fip(self):
        rng = np.random.default_rng(7)
        bench = rng.normal(0.001, 0.01, size=200)
        # Pure market beta=1.5 + zero alpha + tiny noise -> residual momentum near 0
        pure_beta = 1.5 * bench + rng.normal(0.0, 0.0005, size=200)
        rm_beta = compute_residual_momentum_series(pure_beta, bench, window=126, skip=5)
        self.assertLess(abs(float(rm_beta[-1])), 1.5)

        # Positive smooth alpha stock -> positive Residual Momentum AND negative FIP ID
        alpha_stock = 1.0 * bench + 0.0025 + rng.normal(0.0, 0.001, size=200)
        rm_alpha = compute_residual_momentum_series(alpha_stock, bench, window=126, skip=5)
        self.assertGreater(float(rm_alpha[-1]), 1.5)

        smooth_up = np.full(100, 0.004)
        fip_id, cum_r = compute_fip_id_series(smooth_up, window=63)
        self.assertLess(float(fip_id[-1]), -0.8)  # 100% up days, positive cum ret -> ID = -1.0
        self.assertGreater(float(cum_r[-1]), 0.2)

    def test_bns_jump_ratio_and_52w_anchor(self):
        smooth = np.full(40, 0.003)
        jr_smooth = compute_bns_jump_ratio(smooth, window=20)
        self.assertLess(float(jr_smooth[-1]), 0.05)

        jumpy = np.full(40, 0.0005)
        jumpy[35] = 0.15  # single massive discontinuity
        jr_jump = compute_bns_jump_ratio(jumpy, window=20)
        self.assertGreater(float(jr_jump[-1]), 0.70)

        px = np.linspace(100.0, 200.0, 260)
        hi52, lo52 = compute_52w_anchors(px, px + 1.0, px - 1.0, window=252)
        self.assertTrue(0.0 < float(hi52[-1]) <= 1.0)
        self.assertGreater(float(hi52[-1]), 0.98)

    def test_factor_and_macro_strict_lag(self):
        dates = pd.bdate_range("2022-01-03", periods=160)
        panels = {
            "ABC": {
                "dates": dates.to_numpy(dtype="datetime64[ns]"),
                "res_mom_126": np.arange(160, dtype=float) / 100.0,
                "res_mom_63": np.arange(160, dtype=float) / 100.0,
                "fip_id_63": np.zeros(160),
                "cum_r63": np.full(160, 0.1),
                "near_52w_hi": np.full(160, 0.9),
                "near_52w_lo": np.full(160, 0.7),
                "bns_jr_20": np.full(160, 0.1),
            }
        }
        # Mutate entry_day itself (index 150) heavily; query BEFORE index 150 MUST ignore index 150!
        panels_mut = {"ABC": {k: v.copy() for k, v in panels["ABC"].items()}}
        panels_mut["ABC"]["res_mom_126"][150:] = 999.0
        f1 = lookup_lagged_factors(panels, "ABC", dates[150], is_demand=True)
        f2 = lookup_lagged_factors(panels_mut, "ABC", dates[150], is_demand=True)
        self.assertEqual(f1["dir_res_mom_126"], f2["dir_res_mom_126"])

        macro_df = build_or_load_macro_regime(force=False)
        if not macro_df.empty and len(macro_df) > 100:
            test_day = macro_df.index[80]
            m1 = lookup_lagged_macro(macro_df, test_day)
            macro_mut = macro_df.copy()
            macro_mut.loc[macro_mut.index >= test_day, "macro_stress_score"] = 99.0
            m2 = lookup_lagged_macro(macro_mut, test_day)
            self.assertEqual(m1["macro_stress_score"], m2["macro_stress_score"])

    def test_venn_abers_bounds_and_daily_conservative_stop_first(self):
        rng = np.random.default_rng(123)
        scores = np.linspace(0.05, 0.95, 120)
        y = (rng.random(120) < scores).astype(float)
        va = InductiveVennAbers(grid_size=41).fit(scores, y)
        p_va, u, p0, p1 = va.predict_va(np.array([0.15, 0.5, 0.85]))
        self.assertTrue(np.all((0.0 <= p0) & (p0 <= p_va) & (p_va <= p1) & (p1 <= 1.0)))
        self.assertTrue(np.all(u >= 0.0))
        self.assertGreater(float(p_va[2]), float(p_va[0]))

        # Ambiguous daily bar hitting BOTH stop (95) and target (110) must conservatively yield LOSS
        ts = pd.bdate_range("2020-01-01", periods=5).to_numpy(dtype="datetime64[ns]")
        o = np.array([102.0, 100.0, 101.0, 101.0, 101.0])
        h = np.array([103.0, 101.0, 115.0, 102.0, 102.0])
        l = np.array([101.0, 99.5, 94.0, 100.0, 100.0])
        c = np.array([102.0, 100.5, 112.0, 101.0, 101.0])
        rep = daily_replay_conservative((ts, o, h, l, c), "demand", entry=100.0, stop=95.0, target=110.0, scan_start=ts[1])
        self.assertEqual(rep["outcome"], "loss")

    def test_grossman_zhou_surplus_and_portfolio_v2(self):
        self.assertAlmostEqual(grossman_zhou_surplus(300_000, 300_000, 0.12, 0.30), 1.0)
        # Halfway through 12% DD budget -> equity down 6% (282k vs 300k) -> surplus = 0.5
        self.assertAlmostEqual(grossman_zhou_surplus(282_000, 300_000, 0.12, 0.30), 0.5)
        # Deep DD below floor -> clamped at min_mult 0.30
        self.assertAlmostEqual(grossman_zhou_surplus(250_000, 300_000, 0.12, 0.30), 0.30)

        tdf = pd.DataFrame({
            "combo": ["WIT", "MIT", "RMZ"],
            "ticker": ["A.NS", "B.NS", "C.NS"],
            "sector": ["NIFTYIT", "NIFTYBANK", "NIFTYAUTO"],
            "entry_time": pd.to_datetime(["2023-02-01", "2023-03-01", "2023-04-01"]),
            "fill_time": pd.to_datetime(["2023-02-01", "2023-03-01", "2023-04-01"]),
            "exit_time_eff": pd.to_datetime(["2023-02-10", "2023-03-15", "2023-04-12"]),
            "position_cost": [50_000.0, 50_000.0, 50_000.0],
            "rs_net": [2000.0, -1000.0, 2500.0],
            "r_net": [2.0, -1.0, 2.5],
            "risk_mult": [1.0, 1.0, 1.0],
        })
        res_fixed = simulate_portfolio_v2(tdf, PortfolioV2Config(initial_capital=300_000.0, use_compounding=False))
        self.assertAlmostEqual(res_fixed["net_pnl"], 3500.0, places=2)
        res_200 = simulate_portfolio_v2(tdf, PortfolioV2Config(initial_capital=200_000.0, base_risk_pct=0.004, use_compounding=True))
        res_300 = simulate_portfolio_v2(tdf, PortfolioV2Config(initial_capital=300_000.0, base_risk_pct=0.004, use_compounding=True))
        res_550 = simulate_portfolio_v2(tdf, PortfolioV2Config(initial_capital=550_000.0, base_risk_pct=0.004, use_compounding=True))
        self.assertGreater(res_300["net_pnl"], res_200["net_pnl"])
        self.assertGreater(res_550["net_pnl"], res_300["net_pnl"])

    def test_frozen_model_manifest_cutoff_integrity(self):
        import json
        man_path = ROOT / "models" / "frozen_engine_v2" / "manifest.json"
        if man_path.exists():
            man = json.loads(man_path.read_text(encoding="utf-8"))
            emb = pd.Timedelta(days=man.get("embargo_days", 5))
            for tag, info in man["folds"].items():
                cut = pd.Timestamp(info["cutoff"])
                self.assertLess(pd.Timestamp(info["base3_max_entry"]), cut)
                self.assertLess(pd.Timestamp(info["base3_max_exit"]), cut - emb)
                self.assertLess(pd.Timestamp(info["rmz_max_entry"]), cut)
                self.assertLess(pd.Timestamp(info["rmz_max_exit"]), cut - emb)
                self.assertTrue((ROOT / "models" / "frozen_engine_v2" / f"iter5_{tag}.joblib").exists())
                self.assertTrue((ROOT / "models" / "frozen_engine_v2" / f"iter10_{tag}.joblib").exists())


if __name__ == "__main__":
    unittest.main()
