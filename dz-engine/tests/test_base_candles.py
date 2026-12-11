"""Golden checks for the V2 base-candle logic on the user's own charts (native engine + Parquet).

Per-chart zone detection only (no backtest). Runs against cached 1d Parquet/CSV frames.
Run: python3 tests/test_base_candles.py   (exit code 1 if a non-known-gap case fails)
"""
import sys
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from data import DEFAULT_FRAMES_DIR, build_frame, has_frame  # noqa: E402
from zones import LTF_ENTRY_CONFIG, MONTHLY_CONFIG, WEEKLY_CONFIG, detect_zones, make_v2_config  # noqa: E402


def _frame(t, tf):
    if tf == "M":
        return build_frame(t, "daily", "1d", resample_rule="ME", window=None, frames_dir=DEFAULT_FRAMES_DIR)
    if tf == "W":
        return build_frame(t, "daily", "1d", resample_rule="W", window=400, frames_dir=DEFAULT_FRAMES_DIR)
    return build_frame(t, "daily", "1d", resample_rule=None, window=750, frames_dir=DEFAULT_FRAMES_DIR)


def run_case(c):
    df = _frame(c.ticker, c.timeframe)
    base = LTF_ENTRY_CONFIG if c.role == "ltf" else (MONTHLY_CONFIG if c.timeframe == "M" else WEEKLY_CONFIG)
    cfg = make_v2_config(base, c.role, compat_mode=True)
    zs = [z for z in detect_zones(df, config=cfg, allow_wick_to_wick=(c.role == "ltf")) if z.type == c.type]
    f = pd.Timestamp(c.formed_date)
    days = 45 if c.timeframe == "M" else 20
    near = [z for z in zs if abs((df.iloc[z.leg_end_index]["timestamp"] - f).days) <= days]
    if c.expected == "REJECT":
        return (not near), ("no zone" if not near else f"zone {near[-1].proximal_line:.1f}/{near[-1].distal_line:.1f} found")
    if not near:
        return False, "no zone"
    if c.expected == "ACCEPT":
        return True, f"zone {near[-1].proximal_line:.1f}/{near[-1].distal_line:.1f}"
    z = near[-1]
    tol = float(c.tol_pct) / 100
    ok = (abs(z.proximal_line - c.expect_proximal) <= tol * c.expect_proximal and
          abs(z.distal_line - c.expect_distal) <= tol * c.expect_distal)
    return ok, f"zone {z.proximal_line:.1f}/{z.distal_line:.1f} vs user {c.expect_proximal:g}/{c.expect_distal:g} (+-{c.tol_pct:g}%)"


def main():
    cases = pd.read_csv(ROOT / "tests" / "golden" / "base_candle_cases.csv")
    if not has_frame(cases.iloc[0]["ticker"], "1d", DEFAULT_FRAMES_DIR):
        print("SKIP: 1d frame cache missing")
        return 0
    bad = 0
    for c in cases.itertuples():
        ok, msg = run_case(c)
        gap = isinstance(c.known_gap, str) and c.known_gap == "yes"
        tag = "PASS" if ok else ("KNOWN-GAP" if gap else "FAIL")
        bad += (tag == "FAIL")
        print(f"{c.case_id} {c.ticker:14} expected {c.expected:8} {tag:9} {msg}")
    print(f"\nunexpected failures: {bad}")
    return 1 if bad else 0


def test_base_candle_golden():
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
