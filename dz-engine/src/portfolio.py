"""Iteration 4: Crash-Proof Volatility Targeting & Daniel-Moskowitz Breadth Throttle.

Implements:
- Barroso & Santa-Clara (2015) trailing 126-day realized volatility scaling.
- Daniel & Moskowitz (2016) bear-market high-volatility crash avoidance + NSE-500 breadth throttle.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def apply_iteration4_risk_budget(
    df: pd.DataFrame,
    use_barroso: bool = True,
    use_dm_breadth: bool = True,
) -> pd.DataFrame:
    """Apply strictly non-anticipatory Iter 4 risk multipliers across 2021-2026."""
    out = df.copy()
    n = len(out)
    if n == 0:
        out["risk_mult"] = np.array([], dtype=float)
        return out

    # 1. Barroso & Santa-Clara (2015) 126d vol scaling blended with 20d YZ vol ratio
    if use_barroso:
        bv = np.clip(out["barroso_vol_ratio"].to_numpy(dtype=float), 0.65, 1.75)
        yv = np.clip(out["mkt_yz_vol_ratio"].to_numpy(dtype=float), 0.65, 1.75)
        blended_vol = 0.60 * bv + 0.40 * yv
        bsc_mult = np.clip(1.0 / blended_vol, 0.60, 1.35)
    else:
        bsc_mult = np.ones(n, dtype=float)

    # 2. Daniel & Moskowitz (2016) bear-vol crash + NSE-500 breadth asymmetric throttle
    if use_dm_breadth:
        is_dem = out["is_demand"].to_numpy(dtype=int) == 1
        dm_crash = out["dm_crash_flag"].to_numpy(dtype=float) > 0.5
        b50 = out["breadth_50dma"].to_numpy(dtype=float)
        tsm = out["dir_mkt_tsmom"].to_numpy(dtype=float)

        breadth_mult = np.ones(n, dtype=float)
        dem_bad = is_dem & (dm_crash | (b50 < 0.30))
        sup_bad = (~is_dem) & (b50 > 0.72)
        breadth_mult[dem_bad] = 0.55
        breadth_mult[sup_bad] = 0.60
        aligned = (~dem_bad) & (~sup_bad) & (tsm > 0.25)
        breadth_mult[aligned] = 1.12
    else:
        breadth_mult = np.ones(n, dtype=float)

    tot_mult = np.clip(bsc_mult * breadth_mult, 0.45, 1.55)
    out["bsc_mult"] = bsc_mult
    out["breadth_mult"] = breadth_mult
    out["risk_mult"] = tot_mult
    out["rs_net"] = out["rs_net"] * tot_mult
    out["position_cost"] = out["position_cost"] * tot_mult
    return out
