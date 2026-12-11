"""Fast O(log N) trend classification, strict no-lookahead bar visibility, and HTF-LTF zone matching."""
from __future__ import annotations

from typing import Callable, List, Optional, Tuple

import numpy as np
import pandas as pd

from volatility import efficiency_ratio_series, variance_ratio_series
from zones import Zone

MIN_LTF_OVERLAP_FRAC = 0.30


def trend_availability_timestamps(trend_df: pd.DataFrame, trend_tf: str) -> np.ndarray:
    """Actual bar-close timestamp when each trend bar becomes observable without look-ahead.

    - '1d': daily bar labeled YYYY-MM-DD 00:00 closes at 15:30 IST on that date.
    - '2h': 2h bar labeled HH:00 (09:00, 11:00, 13:00, 15:00) closes at min(T + 2h, day 15:30).
    - 'W': pandas resample('W') already labels the week by Sunday 00:00 (after Friday close).
    """
    ts = pd.to_datetime(trend_df["timestamp"])
    if trend_tf == "1d":
        avail = ts.dt.normalize() + pd.Timedelta(hours=15, minutes=30)
    elif trend_tf == "2h":
        avail = ts + pd.Timedelta(hours=2)
        eod = ts.dt.normalize() + pd.Timedelta(hours=15, minutes=30)
        avail = avail.where(avail <= eod, eod)
    else:
        avail = ts
    return avail.to_numpy(dtype="datetime64[ns]")


def build_trend_context(
    trend_df: pd.DataFrame,
    trend_zones: List[Zone],
    trend_tf: str = "1d",
    strict_no_lookahead: bool = True,
) -> dict:
    """Precompute O(log N) trend lookup arrays: break events, running ATH, VR(4), and ER."""
    closes = trend_df["close"].to_numpy(dtype=float)
    raw_ts = pd.to_datetime(trend_df["timestamp"]).to_numpy(dtype="datetime64[ns]")
    avail_ts = trend_availability_timestamps(trend_df, trend_tf) if strict_no_lookahead else raw_ts

    # Precompute zone-break timestamps in O(1) slice search
    events: List[Tuple[np.datetime64, str]] = []
    n = len(closes)
    for z in trend_zones:
        start = z.leg_end_index + 1
        if start >= n:
            continue
        sub = closes[start:]
        hits = np.flatnonzero(sub < z.distal_line) if z.type == "demand" else np.flatnonzero(sub > z.distal_line)
        if len(hits) > 0:
            break_idx = start + int(hits[0])
            events.append((avail_ts[break_idx], "up" if z.type == "supply" else "down"))
    events.sort(key=lambda e: e[0])

    # Precompute trend state after every event in O(E)
    ev_ts = np.array([e[0] for e in events], dtype="datetime64[ns]") if events else np.array([], dtype="datetime64[ns]")
    ev_states: List[str] = []
    state = "sideways"
    pending_dir: Optional[str] = None
    pending_count = 0
    for _, direction in events:
        if state == direction:
            pending_dir, pending_count = None, 0
        elif state == "sideways":
            pending_count = pending_count + 1 if direction == pending_dir else 1
            pending_dir = direction
            if pending_count >= 2:
                state = direction
                pending_dir, pending_count = None, 0
        else:
            state = "sideways"
            pending_dir, pending_count = direction, 1
        ev_states.append(state)

    running_max = np.maximum.accumulate(closes) if n > 0 else np.array([], dtype=float)
    vr4 = variance_ratio_series(closes, q=4, window=32)
    er14 = efficiency_ratio_series(closes, window=14)

    return {
        "avail_ts": avail_ts,
        "closes": closes,
        "running_max": running_max,
        "ev_ts": ev_ts,
        "ev_states": ev_states,
        "vr4": vr4,
        "er14": er14,
    }


def query_trend(ctx: Optional[dict], query_ts) -> Tuple[Optional[str], float, float]:
    """O(log N) lookup returning (trend_state, vr4, er14) strictly observable at query_ts."""
    if ctx is None or len(ctx["avail_ts"]) == 0:
        return None, float("nan"), float("nan")
    q = np.datetime64(pd.Timestamp(query_ts))
    idx = int(np.searchsorted(ctx["avail_ts"], q, side="right")) - 1
    if idx < 0:
        return None, float("nan"), float("nan")

    vr_val = float(ctx["vr4"][idx])
    er_val = float(ctx["er14"][idx])

    # All-time-high override (strictly up to idx)
    if ctx["closes"][idx] >= ctx["running_max"][idx]:
        return "up", vr_val, er_val

    if len(ctx["ev_ts"]) == 0:
        return "sideways", vr_val, er_val
    ev_idx = int(np.searchsorted(ctx["ev_ts"], q, side="right")) - 1
    if ev_idx < 0:
        return "sideways", vr_val, er_val
    return ctx["ev_states"][ev_idx], vr_val, er_val


def _htf_wick_tested_at(htf_low: np.ndarray, htf_high: np.ndarray, htf_ts: np.ndarray, hz: Zone):
    wick_ext = float(htf_high[hz.base_start_index:hz.base_end_index + 1].max()) if hz.type == "demand" else float(
        htf_low[hz.base_start_index:hz.base_end_index + 1].min()
    )
    start = hz.leg_end_index + 1
    if start >= len(htf_ts):
        return None
    hits = np.flatnonzero(htf_low[start:] <= wick_ext) if hz.type == "demand" else np.flatnonzero(htf_high[start:] >= wick_ext)
    if len(hits) == 0:
        return None
    return htf_ts[start + int(hits[0])]


def _default_ltf_rank(cand: dict) -> tuple:
    """Sort key: most recently formed LTF zone, overlap fraction tiebreak."""
    return (cand["ltf_formed_at"], cand["overlap_frac"])


def match_zones(
    htf_zones: List[Zone],
    htf_df: pd.DataFrame,
    ltf_zones: List[Zone],
    ltf_df: pd.DataFrame,
    trend_ctx: Optional[dict] = None,
    min_overlap_frac: float = MIN_LTF_OVERLAP_FRAC,
    rank_fn: Optional[Callable[[dict], tuple]] = None,
    apply_trend_filter: bool = True,
) -> List[dict]:
    """Match HTF bias zones to concurrent, still-fresh LTF entry zones."""
    if not htf_zones or not ltf_zones or htf_df.empty or ltf_df.empty:
        return []

    rank_key = rank_fn or _default_ltf_rank
    htf_ts = pd.to_datetime(htf_df["timestamp"]).to_numpy(dtype="datetime64[ns]")
    htf_norm = pd.to_datetime(htf_df["timestamp"]).dt.normalize().to_numpy(dtype="datetime64[ns]")
    htf_low = htf_df["low"].to_numpy(dtype=float)
    htf_high = htf_df["high"].to_numpy(dtype=float)

    ltf_ts = pd.to_datetime(ltf_df["timestamp"]).to_numpy(dtype="datetime64[ns]")
    ltf_norm = pd.to_datetime(ltf_df["timestamp"]).dt.normalize().to_numpy(dtype="datetime64[ns]")

    # Precompute confirm_cutoff per unique HTF normalized date
    # For each HTF zone, filter HTF trend at formation first
    pre_ltf = []
    for lz in ltf_zones:
        l_lo = min(lz.proximal_line, lz.distal_line)
        l_hi = max(lz.proximal_line, lz.distal_line)
        l_h = l_hi - l_lo
        if l_h <= 0:
            continue
        lf_ts = ltf_ts[lz.leg_end_index]
        lf_norm = ltf_norm[lz.leg_end_index]
        t_ts = np.datetime64(pd.Timestamp(lz.tested_at_timestamp)) if lz.tested_at_timestamp is not None else None
        pre_ltf.append((lz, l_lo, l_hi, l_h, lf_ts, lf_norm, t_ts))

    matches: List[dict] = []
    for hz in htf_zones:
        h_formed_ts = htf_ts[hz.leg_end_index]
        if apply_trend_filter and trend_ctx is not None:
            tr_htf, _, _ = query_trend(trend_ctx, h_formed_ts)
            if tr_htf is None:
                continue
            if hz.type == "demand" and tr_htf == "down":
                continue
            if hz.type == "supply" and tr_htf == "up":
                continue

        h_lo = min(hz.proximal_line, hz.distal_line)
        h_hi = max(hz.proximal_line, hz.distal_line)
        win_start = htf_norm[hz.base_start_index]
        win_end = htf_norm[hz.leg_end_index]

        idx_cut = int(np.searchsorted(ltf_norm, win_end, side="right")) - 1
        confirm_cutoff = ltf_ts[idx_cut] if idx_cut >= 0 else win_end

        cands = []
        for lz, l_lo, l_hi, l_h, lf_ts, lf_norm, t_ts in pre_ltf:
            if lz.type != hz.type:
                continue
            if not (win_start <= lf_norm <= win_end):
                continue
            if t_ts is not None and t_ts <= confirm_cutoff:
                continue
            overlap = min(h_hi, l_hi) - max(h_lo, l_lo)
            overlap_frac = overlap / l_h
            if overlap_frac < min_overlap_frac:
                continue
            cands.append({"lz": lz, "ltf_formed_at": lf_ts, "overlap_frac": overlap_frac})

        if not cands:
            continue

        cands.sort(key=rank_key, reverse=True)
        best = cands[0]
        best_lz: Zone = best["lz"]

        htf_wick_test_ts = _htf_wick_tested_at(htf_low, htf_high, htf_ts, hz)
        if htf_wick_test_ts is not None and best_lz.tested_at_index is not None:
            htf_test_day = htf_wick_test_ts.astype("datetime64[D]")
            entry_day = ltf_ts[best_lz.tested_at_index].astype("datetime64[D]")
            if htf_test_day < entry_day:
                continue

        trend_at_entry, vr4_entry, er_entry = (None, float("nan"), float("nan"))
        if trend_ctx is not None and best_lz.tested_at_index is not None:
            entry_ts = ltf_ts[best_lz.tested_at_index]
            trend_at_entry, vr4_entry, er_entry = query_trend(trend_ctx, entry_ts)
            if apply_trend_filter and trend_at_entry is not None:
                if hz.type == "demand" and trend_at_entry == "down":
                    continue
                if hz.type == "supply" and trend_at_entry == "up":
                    continue

        matches.append({
            "type": hz.type,
            "htf_zone": hz,
            "ltf_zone": best_lz,
            "htf_proximal": hz.proximal_line,
            "htf_distal": hz.distal_line,
            "htf_formed_at": pd.Timestamp(h_formed_ts),
            "htf_base_start_at": pd.Timestamp(htf_ts[hz.base_start_index]),
            "ltf_proximal": best_lz.proximal_line,
            "ltf_distal": best_lz.distal_line,
            "ltf_formed_at": pd.Timestamp(best["ltf_formed_at"]),
            "overlap_frac_of_ltf": float(best["overlap_frac"]),
            "ltf_tested_at_index": best_lz.tested_at_index,
            "htf_strong_legout": hz.has_strong_legout,
            "ltf_strong_legout": best_lz.has_strong_legout,
            "trend_state_at_entry": trend_at_entry,
            "trend_vr4": vr4_entry,
            "trend_er": er_entry,
            "zone_age_bars": (
                int(best_lz.tested_at_index - best_lz.leg_end_index)
                if best_lz.tested_at_index is not None else None
            ),
        })
    return matches
