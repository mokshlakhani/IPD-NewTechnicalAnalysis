"""Vectorized Supply & Demand zone detection with exact legacy parity mode and upgraded math mode."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import List, Literal, Optional, Tuple

import numpy as np
import pandas as pd

from fast_kernels import HAS_NUMBA, detect_direction_jit
from volatility import rogers_satchell_bar, wilder_atr_arrays, yang_zhang_vol, yz_coil_impulse_features

ZoneType = Literal["demand", "supply"]


@dataclass
class ZoneConfig:
    atr_period: int = 14
    impulse_body_atr_mult: float = 1.3
    impulse_close_range_pct: float = 0.75
    max_leg_candles: int = 3
    base_body_atr_mult: float = 0.5
    max_base_candles: int = 3
    max_base_range_to_leg_range: float = 0.5
    min_zone_width_atr_mult: float = 0.5
    departure_tolerance_atr_mult: float = 0.0
    base_extension_atr_mult: float = float("inf")
    distal_buffer_atr_mult: float = 0.1
    legout_gap_atr_mult: float = 1.0
    base_candle_max_range_atr_mult: float = float("inf")
    reject_long_base: bool = False
    base_body_range_frac: float = 0.5
    require_legout_beyond_legin: bool = False
    # V2 / upgraded fields
    new_base: bool = False
    base_wick_to_body: float = 0.5
    base_candle_max_range_atr: float = float("inf")
    line_candles: Optional[int] = None
    legout_beyond_base_wick: bool = False
    absorb_extra_leg: int = 0
    reject_base_drift: Optional[float] = None
    # Upgraded math controls (Iteration 1 & 2)
    compat_mode: bool = True
    true_wick_half_body: bool = False     # if True: enforce body <= 0.5 * range (fixing (rng-body)>0.5*body == body<2/3*rng)
    pre_breakout_atr: bool = False        # if True: use atr[leg_start - 1] instead of self-inflated leg ATR
    osler_cushion: bool = False           # if True: push stop just beyond nearby round-number stop cluster
    osler_near_atr: float = 0.15
    osler_max_add_atr: float = 0.25


DEFAULT_CONFIG = ZoneConfig()
MONTHLY_CONFIG = ZoneConfig(
    impulse_body_atr_mult=1.0,
    max_base_candles=5,
    max_base_range_to_leg_range=1.5,
    min_zone_width_atr_mult=0.4,
    departure_tolerance_atr_mult=0.25,
    base_extension_atr_mult=0.15,
    legout_gap_atr_mult=0.5,
)
WEEKLY_CONFIG = ZoneConfig(
    max_base_candles=5,
    max_base_range_to_leg_range=1.5,
    min_zone_width_atr_mult=0.4,
    departure_tolerance_atr_mult=0.25,
    base_extension_atr_mult=0.15,
    legout_gap_atr_mult=0.5,
)
LTF_ENTRY_CONFIG = replace(DEFAULT_CONFIG, max_leg_candles=2, require_legout_beyond_legin=True)
TREND_ZONE_CONFIG = replace(
    WEEKLY_CONFIG,
    impulse_body_atr_mult=0.8,
    base_body_atr_mult=0.7,
    max_leg_candles=4,
    max_base_range_to_leg_range=2.5,
    min_zone_width_atr_mult=0.2,
    departure_tolerance_atr_mult=0.4,
    base_extension_atr_mult=float("inf"),
)


@dataclass
class Zone:
    type: ZoneType
    proximal_line: float
    distal_line: float
    base_start_index: int
    base_end_index: int
    leg_start_index: int
    leg_end_index: int
    fresh: bool = True
    tested_at_index: Optional[int] = None
    tested_at_timestamp: Optional[object] = None
    has_strong_legout: bool = False
    # Continuous diagnostic / microstructure fields
    base_count: int = 0
    base_range: float = 0.0
    leg_range: float = 0.0
    base_to_leg: float = 0.0
    exciting_candles: int = 1
    has_gap: bool = False
    strength: int = 1
    yz_coil_ratio: float = float("nan")
    yz_impulse_z: float = float("nan")
    zone_atr: float = float("nan")
    osler_dist_atr: float = float("nan")
    osler_nudged: bool = False


def round_number_step(price: float) -> float:
    """Psychological round-number grid step (Osler 2000/2003 order clustering)."""
    if price >= 2500.0:
        return 100.0
    if price >= 500.0:
        return 50.0
    if price >= 100.0:
        return 10.0
    return 5.0


def nearest_round_distance_atr(price: float, atr_val: float, direction: ZoneType) -> Tuple[float, float]:
    """Return (signed_dist_to_round_beyond_stop_in_atr, target_round_level).

    For demand (stop below price), check nearest round level <= price + eps or just below `price`.
    Specifically: distance from stop to the nearest round level that sits on the stop side
    (below stop for demand, above stop for supply) or right at stop.
    """
    if not np.isfinite(atr_val) or atr_val <= 0 or price <= 0:
        return float("inf"), float("nan")
    step = round_number_step(price)
    if direction == "demand":
        lvl = np.floor(price / step) * step
        dist = (price - lvl) / atr_val
    else:
        lvl = np.ceil(price / step) * step
        dist = (lvl - price) / atr_val
    return float(dist), float(lvl)


def apply_osler_cushion(
    distal_line: float,
    atr_val: float,
    direction: ZoneType,
    near_atr: float = 0.15,
    max_add_atr: float = 0.25,
) -> Tuple[float, float, bool]:
    """Push stop just past a nearby round-number stop cluster so retail stop sweeps don't clip it."""
    dist_atr, lvl = nearest_round_distance_atr(distal_line, atr_val, direction)
    if not np.isfinite(dist_atr) or dist_atr > near_atr:
        return distal_line, dist_atr, False
    # Nudge just past the round number by 0.04 * ATR, capped at max_add_atr
    needed = dist_atr + 0.04
    if needed > max_add_atr:
        return distal_line, dist_atr, False
    shift = needed * atr_val
    new_distal = (distal_line - shift) if direction == "demand" else (distal_line + shift)
    return float(new_distal), dist_atr, True


def make_v2_config(
    base_cfg: ZoneConfig,
    role: Literal["htf", "ltf"],
    combo: Optional[str] = None,
    htf_cap: int = 5,
    ltf_cap: int = 5,
    strict_htf: bool = False,
    legout_beyond_base_wick: bool = True,
    htf_base_to_leg_cap: Optional[float] = None,
    distal_buffer_atr: Optional[float] = None,
    compat_mode: bool = True,
    true_wick_half_body: bool = False,
    pre_breakout_atr: bool = False,
    osler_cushion: bool = False,
) -> ZoneConfig:
    """Build an explicit ZoneConfig for HTF or LTF under V2 or upgraded math settings."""
    kw = dict(
        new_base=True,
        base_extension_atr_mult=float("inf"),
        base_wick_to_body=0.5,
        base_candle_max_range_atr=2.5,
        compat_mode=compat_mode,
        true_wick_half_body=true_wick_half_body,
        pre_breakout_atr=pre_breakout_atr,
        osler_cushion=osler_cushion,
    )
    if role == "ltf":
        kw["max_base_candles"] = ltf_cap
        kw["max_base_range_to_leg_range"] = 0.6
        kw["line_candles"] = 3
        kw["legout_beyond_base_wick"] = False
        if distal_buffer_atr is not None:
            kw["distal_buffer_atr_mult"] = distal_buffer_atr
    else:
        kw["max_base_candles"] = htf_cap
        kw["base_extension_atr_mult"] = 0.4
        kw["max_base_range_to_leg_range"] = 1.25
        kw["legout_beyond_base_wick"] = legout_beyond_base_wick
        if strict_htf:
            kw["impulse_body_atr_mult"] = 1.35
            kw["impulse_close_range_pct"] = 0.78
            kw["max_base_range_to_leg_range"] = 1.25
        if htf_base_to_leg_cap is not None:
            kw["max_base_range_to_leg_range"] = min(kw["max_base_range_to_leg_range"], htf_base_to_leg_cap)
    return replace(base_cfg, **kw)


def _detect_one_direction(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    ts: Optional[np.ndarray],
    atr: np.ndarray,
    yz_vol: np.ndarray,
    rs_bar: np.ndarray,
    direction: ZoneType,
    config: ZoneConfig,
    allow_wick_to_wick: bool,
) -> List[Zone]:
    n = len(c)
    if n == 0:
        return []

    is_demand = direction == "demand"
    body = np.abs(c - o)
    rng = h - l
    atr_ok = ~np.isnan(atr)
    rng_pos = rng > 0
    safe_rng = np.where(rng_pos, rng, 1.0)

    if is_demand:
        same_dir = c > o
        close_pos = (c - l) / safe_rng
    else:
        same_dir = c < o
        close_pos = (h - c) / safe_rng

    imp_mask = atr_ok & rng_pos & same_dir & (body >= config.impulse_body_atr_mult * atr) & (close_pos >= config.impulse_close_range_pct)
    legacy_base_cand = atr_ok & (body <= config.base_body_atr_mult * atr)

    if config.new_base:
        not_imp_either = ~(
            atr_ok & rng_pos & (body >= config.impulse_body_atr_mult * atr) & (
                ((c > o) & (((c - l) / safe_rng) >= config.impulse_close_range_pct))
                | ((c < o) & (((h - c) / safe_rng) >= config.impulse_close_range_pct))
            )
        )
        if config.true_wick_half_body:
            wick_test = body <= config.base_body_range_frac * rng
        else:
            wick_test = (rng - body) > config.base_wick_to_body * body
        v2_base_cand = atr_ok & not_imp_either & (
            (~rng_pos) | ((rng <= config.base_candle_max_range_atr * atr) & (wick_test | (body <= config.base_body_atr_mult * atr)))
        )

    # Step 1: find impulsive legs (vectorized mask + fast index scan)
    legs: List[Tuple[int, int]] = []
    i = 0
    max_leg = config.max_leg_candles
    while i < n:
        if not imp_mask[i]:
            i += 1
            continue
        start = end = i
        while end + 1 < n and imp_mask[end + 1] and (end - start + 1) < max_leg:
            end += 1
        j = start - 1
        while j >= 0 and (end - j + 1) <= max_leg:
            if not atr_ok[j]:
                break
            if same_dir[j] and not legacy_base_cand[j]:
                start = j
                j -= 1
            else:
                break
        legs.append((start, end))
        i = end + 1

    # Step 2..5: walk back base, construct zone, validate, and apply freshness
    zones: List[Zone] = []
    for leg_start, leg_end in legs:
        if leg_start == 0:
            continue

        if config.new_base:
            # Walk full contiguous base run up to 80
            idx = []
            j = leg_start - 1
            while j >= 0 and len(idx) < 80:
                if not v2_base_cand[j]:
                    break
                idx.append(j)
                j -= 1
            if not idx:
                continue
            full_base_count = len(idx)
            if full_base_count > config.max_base_candles:
                continue
            use_idx = idx[:config.line_candles] if config.line_candles else idx
            atr_idx_ref = max(0, leg_start - 1) if config.pre_breakout_atr else leg_start
            ref_atr = atr[atr_idx_ref]
            ext = config.base_extension_atr_mult * ref_atr if np.isfinite(ref_atr) else float("inf")
            used, lo, hi = [], None, None
            for k in use_idx:
                nlo = l[k] if lo is None else min(lo, l[k])
                nhi = h[k] if hi is None else max(hi, h[k])
                if lo is not None and (nhi - nlo) - (hi - lo) > ext:
                    break
                used.append(k)
                lo, hi = nlo, nhi
            base_start, base_end = min(used), max(used)
        else:
            atr_idx_ref = max(0, leg_start - 1) if config.pre_breakout_atr else leg_start
            ref_atr = atr[atr_idx_ref]
            ext_cap = None if not np.isfinite(ref_atr) else config.base_extension_atr_mult * ref_atr
            single_cap = None if not np.isfinite(ref_atr) else config.base_candle_max_range_atr_mult * ref_atr
            base_indices = []
            r_lo, r_hi = None, None
            j = leg_start - 1
            while j >= 0 and len(base_indices) < config.max_base_candles:
                if not legacy_base_cand[j]:
                    break
                if single_cap is not None and rng[j] > single_cap:
                    break
                nlo = l[j] if r_lo is None else min(r_lo, l[j])
                nhi = h[j] if r_hi is None else max(r_hi, h[j])
                if ext_cap is not None and r_lo is not None and ((nhi - nlo) - (r_hi - r_lo)) > ext_cap:
                    break
                r_lo, r_hi = nlo, nhi
                base_indices.append(j)
                j -= 1
            if not base_indices:
                continue
            base_start, base_end = min(base_indices), max(base_indices)
            full_base_count = len(base_indices)

        # Strong legout / gap check
        atr_ref_leg = atr[max(0, leg_start - 1)] if config.pre_breakout_atr else atr[leg_start]
        has_gap_atr = bool(np.isfinite(atr_ref_leg) and abs(o[leg_start] - c[leg_start - 1]) > config.legout_gap_atr_mult * atr_ref_leg)
        strong_legout = bool((leg_end > leg_start) or has_gap_atr)

        # Open gap out of last base candle (for strength=2 definition)
        gap_out = bool(o[leg_start] > h[base_end]) if is_demand else bool(o[leg_start] < l[base_end])
        exciting = int(imp_mask[leg_start:leg_end + 1].sum())
        strength = 2 if (gap_out or exciting >= 2) else (1 if exciting == 1 else 0)

        distal_buffer = 0.0 if not np.isfinite(atr_ref_leg) else config.distal_buffer_atr_mult * float(atr_ref_leg)
        b_o = o[base_start:base_end + 1]
        b_h = h[base_start:base_end + 1]
        b_l = l[base_start:base_end + 1]
        b_c = c[base_start:base_end + 1]

        use_w2w = strong_legout and allow_wick_to_wick
        if is_demand:
            proximal = float(b_h.max()) if use_w2w else float(max(b_o.max(), b_c.max()))
            distal = float(b_l.min()) - distal_buffer
        else:
            proximal = float(b_l.min()) if use_w2w else float(min(b_o.min(), b_c.min()))
            distal = float(b_h.max()) + distal_buffer

        osler_dist_atr = float("nan")
        osler_nudged = False
        if config.osler_cushion and np.isfinite(atr_ref_leg) and atr_ref_leg > 0:
            distal, osler_dist_atr, osler_nudged = apply_osler_cushion(
                distal, float(atr_ref_leg), direction,
                near_atr=config.osler_near_atr, max_add_atr=config.osler_max_add_atr,
            )

        # Rule 1: legout closes beyond legin
        if config.require_legout_beyond_legin and base_start - 1 >= 0:
            legin_idx = base_start - 1
            if is_demand and c[leg_end] <= h[legin_idx]:
                continue
            if (not is_demand) and c[leg_end] >= l[legin_idx]:
                continue

        # Validity checks
        leg_rng = float(h[leg_end] - l[leg_start]) if is_demand else float(h[leg_start] - l[leg_end])
        if leg_rng <= 0:
            continue
        base_rng = float(b_h.max() - b_l.min())
        if base_rng > config.max_base_range_to_leg_range * leg_rng:
            continue

        atr_valid_ref = atr[max(0, leg_start - 1)] if config.pre_breakout_atr else atr[leg_end]
        if not np.isfinite(atr_valid_ref):
            continue
        dep_tol = config.departure_tolerance_atr_mult * float(atr_valid_ref)
        if is_demand:
            if not (l[leg_start:leg_end + 1] >= distal - dep_tol).all():
                continue
        else:
            if not (h[leg_start:leg_end + 1] <= distal + dep_tol).all():
                continue

        zone_width = abs(proximal - distal)
        if zone_width < config.min_zone_width_atr_mult * float(atr_valid_ref):
            continue

        if config.legout_beyond_base_wick:
            if is_demand and c[leg_end] <= float(b_h.max()):
                continue
            if (not is_demand) and c[leg_end] >= float(b_l.min()):
                continue

        if config.reject_base_drift:
            a_drift = atr[atr_idx_ref]
            if np.isfinite(a_drift) and a_drift > 0:
                d = (c[base_end] - c[base_start]) / float(a_drift)
                if (d if is_demand else -d) >= config.reject_base_drift:
                    continue

        # Freshness scan (vectorized argmax over boolean slice)
        start_scan = leg_end + 1
        fresh = True
        tested_idx = None
        tested_ts = None
        if start_scan < n:
            hits = (l[start_scan:] <= proximal) if is_demand else (h[start_scan:] >= proximal)
            if hits.any():
                tested_idx = start_scan + int(np.argmax(hits))
                fresh = False
                if ts is not None:
                    tested_ts = pd.Timestamp(ts[tested_idx])

        coil_r, imp_z = yz_coil_impulse_features(o, h, l, c, yz_vol, rs_bar, base_start, base_end, leg_start, leg_end)

        zones.append(
            Zone(
                type=direction,
                proximal_line=proximal,
                distal_line=distal,
                base_start_index=base_start,
                base_end_index=base_end,
                leg_start_index=leg_start,
                leg_end_index=leg_end,
                fresh=fresh,
                tested_at_index=tested_idx,
                tested_at_timestamp=tested_ts,
                has_strong_legout=strong_legout,
                base_count=full_base_count,
                base_range=base_rng,
                leg_range=leg_rng,
                base_to_leg=base_rng / leg_rng,
                exciting_candles=exciting,
                has_gap=gap_out,
                strength=strength,
                yz_coil_ratio=coil_r,
                yz_impulse_z=imp_z,
                zone_atr=float(atr_ref_leg) if np.isfinite(atr_ref_leg) else float("nan"),
                osler_dist_atr=osler_dist_atr,
                osler_nudged=osler_nudged,
            )
        )
    return zones


def _detect_one_direction_jit(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    ts: Optional[np.ndarray],
    atr: np.ndarray,
    yz_vol: np.ndarray,
    rs_bar: np.ndarray,
    direction: ZoneType,
    config: ZoneConfig,
    allow_wick_to_wick: bool,
) -> List[Zone]:
    if len(c) == 0:
        return []
    is_demand = direction == "demand"
    ext_mult = 1e30 if not np.isfinite(config.base_extension_atr_mult) else float(config.base_extension_atr_mult)
    b_max_r_leg = 1e30 if not np.isfinite(config.base_candle_max_range_atr_mult) else float(config.base_candle_max_range_atr_mult)
    v2_max_r = 1e30 if not np.isfinite(config.base_candle_max_range_atr) else float(config.base_candle_max_range_atr)
    line_c = int(config.line_candles) if config.line_candles else 0
    drift = float(config.reject_base_drift) if config.reject_base_drift else 0.0

    res = detect_direction_jit(
        o, h, l, c, atr, is_demand,
        float(config.impulse_body_atr_mult), float(config.impulse_close_range_pct), int(config.max_leg_candles),
        float(config.base_body_atr_mult), int(config.max_base_candles), float(config.max_base_range_to_leg_range),
        float(config.min_zone_width_atr_mult), float(config.departure_tolerance_atr_mult), ext_mult,
        float(config.distal_buffer_atr_mult), float(config.legout_gap_atr_mult), b_max_r_leg,
        bool(config.require_legout_beyond_legin), bool(allow_wick_to_wick), bool(config.new_base),
        float(config.base_wick_to_body), float(config.base_body_range_frac), v2_max_r,
        line_c, bool(config.legout_beyond_base_wick), drift,
        bool(config.true_wick_half_body), bool(config.pre_breakout_atr), bool(config.osler_cushion),
        float(config.osler_near_atr), float(config.osler_max_add_atr),
    )
    (prox_a, dist_a, bs_a, be_a, ls_a, le_a, fresh_a, test_a, strong_a,
     bcnt_a, brng_a, lrng_a, exc_a, gap_a, str_a, atr_a, odist_a, onudge_a) = res

    zones: List[Zone] = []
    for idx in range(len(prox_a)):
        bs = int(bs_a[idx])
        be = int(be_a[idx])
        ls = int(ls_a[idx])
        le = int(le_a[idx])
        t_idx = int(test_a[idx]) if test_a[idx] >= 0 else None
        t_ts = pd.Timestamp(ts[t_idx]) if (t_idx is not None and ts is not None) else None
        coil_r, imp_z = yz_coil_impulse_features(o, h, l, c, yz_vol, rs_bar, bs, be, ls, le)
        zones.append(
            Zone(
                type=direction,
                proximal_line=float(prox_a[idx]),
                distal_line=float(dist_a[idx]),
                base_start_index=bs,
                base_end_index=be,
                leg_start_index=ls,
                leg_end_index=le,
                fresh=bool(fresh_a[idx]),
                tested_at_index=t_idx,
                tested_at_timestamp=t_ts,
                has_strong_legout=bool(strong_a[idx]),
                base_count=int(bcnt_a[idx]),
                base_range=float(brng_a[idx]),
                leg_range=float(lrng_a[idx]),
                base_to_leg=float(brng_a[idx] / lrng_a[idx]) if lrng_a[idx] > 0 else 0.0,
                exciting_candles=int(exc_a[idx]),
                has_gap=bool(gap_a[idx]),
                strength=int(str_a[idx]),
                yz_coil_ratio=coil_r,
                yz_impulse_z=imp_z,
                zone_atr=float(atr_a[idx]) if np.isfinite(atr_a[idx]) else float("nan"),
                osler_dist_atr=float(odist_a[idx]),
                osler_nudged=bool(onudge_a[idx]),
            )
        )
    return zones


def detect_zones(
    df: pd.DataFrame,
    atr_period: int = 14,
    config: ZoneConfig = DEFAULT_CONFIG,
    allow_wick_to_wick: bool = True,
    use_jit: bool = True,
) -> List[Zone]:
    """Fast Numba-JIT / NumPy-vectorized zone detector with optional V2 dedup and YZ microstructure features."""
    if df.empty:
        return []
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    ts = df["timestamp"].to_numpy() if "timestamp" in df.columns else None
    atr = wilder_atr_arrays(h, l, c, period=atr_period)
    yz_vol = yang_zhang_vol(o, h, l, c, window=atr_period, annualize=False)
    rs_bar = rogers_satchell_bar(o, h, l, c)

    fn = _detect_one_direction_jit if (use_jit and HAS_NUMBA) else _detect_one_direction
    dz = fn(o, h, l, c, ts, atr, yz_vol, rs_bar, "demand", config, allow_wick_to_wick)
    sz = fn(o, h, l, c, ts, atr, yz_vol, rs_bar, "supply", config, allow_wick_to_wick)
    all_zones = dz + sz
    all_zones.sort(key=lambda z: z.leg_start_index)

    if config.new_base:
        seen, deduped = set(), []
        for z in all_zones:
            key = (z.type, round(z.proximal_line, 6), round(z.distal_line, 6))
            if key not in seen:
                seen.add(key)
                deduped.append(z)
        return deduped
    return all_zones
