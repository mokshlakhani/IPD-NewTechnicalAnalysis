"""Intra-minute path rule for trades that stay AMBIGUOUS after the 1-minute drill-down (docs/RULES.md R45)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from exits import minute_replay  # noqa: E402

T0 = pd.Timestamp("2025-01-01 09:15")


def bars(rows):
    return pd.DataFrame([dict(timestamp=T0 + pd.Timedelta(minutes=i), open=o, high=h, low=l, close=c) for i, (o, h, l, c) in enumerate(rows)])


def test_old_behaviour_stays_ambiguous_without_the_rule():
    b = bars([(105, 125, 99, 120)])   # demand, entry 100, stop 95, target 110: the fill minute reaches the target
    assert minute_replay(b, "demand", 100, 95, 110, T0)["outcome"] == "AMBIGUOUS"


def test_target_in_fill_minute_with_entry_first_is_a_win():
    b = bars([(103, 125, 99, 120)])   # open closer to the low -> O-L-H-C: dips to the entry first, then runs to the target
    r = minute_replay(b, "demand", 100, 95, 110, T0, intrabar=True)
    assert r["outcome"] == "win" and abs(r["r"] - 2.0) < 1e-9


def test_target_touched_before_the_entry_is_not_a_win():
    b = bars([(109, 111, 99, 100), (100, 101, 99, 100)])   # open 109 is closer to the high (111) -> O-H-L-C: the target (110) is touched BEFORE the entry (100) fills; the trade carries on (open)
    r = minute_replay(b, "demand", 100, 95, 110, T0, intrabar=True)
    assert r["outcome"] == "OPEN"


def test_stop_and_target_in_the_fill_minute_follow_the_path():
    b = bars([(103, 125, 90, 100)])   # O-L-H-C: entry, then the stop (90 <= 95) comes before the target -> loss
    r = minute_replay(b, "demand", 100, 95, 110, T0, intrabar=True)
    assert r["outcome"] == "loss" and abs(r["r"] + 1.0) < 1e-9


def test_gap_fill_beyond_the_stop_is_filled_and_stopped_at_the_open():
    b = bars([(90, 94, 88, 92)])   # opens below the stop
    r = minute_replay(b, "demand", 100, 95, 110, T0, intrabar=True)
    assert r["outcome"] == "loss" and abs(r["r"]) < 1e-9


def test_supply_mirror():
    b = bars([(97, 101, 75, 80)])   # supply: entry 100, stop 105, target 90; O-H-L-C: touches the entry on the way up, then falls to the target
    r = minute_replay(b, "supply", 100, 105, 90, T0, intrabar=True)
    assert r["outcome"] == "win"
