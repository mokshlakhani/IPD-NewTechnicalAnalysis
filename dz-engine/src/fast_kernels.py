"""Numba-compiled C-speed numerical kernels for ATR, zone detection, and dynamic bar replay.

Falls back transparently to pure Python/NumPy if Numba is unavailable.
"""
from __future__ import annotations

import math
import numpy as np

try:
    from numba import njit
    HAS_NUMBA = True
except Exception:  # pragma: no cover
    HAS_NUMBA = False

    def njit(*args, **kwargs):
        def wrap(fn):
            return fn
        return wrap


@njit(cache=True)
def wilder_atr_jit(high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14) -> np.ndarray:
    n = len(close)
    atr = np.empty(n, dtype=np.float64)
    atr[:] = np.nan
    if n < period or n < 2 or n <= period:
        return atr
    tr = np.empty(n, dtype=np.float64)
    tr[0] = np.nan
    for i in range(1, n):
        hl = high[i] - low[i]
        hc = abs(high[i] - close[i - 1])
        lc = abs(low[i] - close[i - 1])
        m = hl if hl >= hc else hc
        tr[i] = m if m >= lc else lc
    s = 0.0
    for i in range(1, period + 1):
        s += tr[i]
    seed = s / period
    atr[period] = seed
    inv_p = 1.0 / period
    prev_p = period - 1.0
    for i in range(period + 1, n):
        seed = (seed * prev_p + tr[i]) * inv_p
        atr[i] = seed
    return atr


@njit(cache=True)
def _round_step_jit(price: float) -> float:
    if price >= 2500.0:
        return 100.0
    if price >= 500.0:
        return 50.0
    if price >= 100.0:
        return 10.0
    return 5.0


@njit(cache=True)
def _apply_osler_jit(distal: float, atr_val: float, is_demand: bool, near_atr: float, max_add_atr: float):
    if not np.isfinite(atr_val) or atr_val <= 0.0 or distal <= 0.0:
        return distal, np.nan, 0
    step = _round_step_jit(distal)
    if is_demand:
        lvl = math.floor(distal / step) * step
        dist = (distal - lvl) / atr_val
    else:
        lvl = math.ceil(distal / step) * step
        dist = (lvl - distal) / atr_val
    if not np.isfinite(dist) or dist > near_atr:
        return distal, dist, 0
    needed = dist + 0.04
    if needed > max_add_atr:
        return distal, dist, 0
    shift = needed * atr_val
    new_d = (distal - shift) if is_demand else (distal + shift)
    return new_d, dist, 1


@njit(cache=True)
def detect_direction_jit(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    atr: np.ndarray,
    is_demand: bool,
    impulse_body_atr_mult: float,
    impulse_close_range_pct: float,
    max_leg_candles: int,
    base_body_atr_mult: float,
    max_base_candles: int,
    max_base_range_to_leg_range: float,
    min_zone_width_atr_mult: float,
    departure_tolerance_atr_mult: float,
    base_extension_atr_mult: float,
    distal_buffer_atr_mult: float,
    legout_gap_atr_mult: float,
    base_candle_max_range_atr_mult: float,
    require_legout_beyond_legin: bool,
    allow_wick_to_wick: bool,
    new_base: bool,
    base_wick_to_body: float,
    base_body_range_frac: float,
    base_candle_max_range_atr: float,
    line_candles: int,
    legout_beyond_base_wick: bool,
    reject_base_drift: float,
    true_wick_half_body: bool,
    pre_breakout_atr: bool,
    osler_cushion: bool,
    osler_near_atr: float,
    osler_max_add_atr: float,
):
    n = len(c)
    imp_mask = np.zeros(n, dtype=np.uint8)
    same_dir = np.zeros(n, dtype=np.uint8)
    leg_base_cand = np.zeros(n, dtype=np.uint8)
    v2_base_cand = np.zeros(n, dtype=np.uint8)

    for i in range(n):
        ai = atr[i]
        if not np.isfinite(ai):
            continue
        body = abs(c[i] - o[i])
        rng = h[i] - l[i]
        is_up = c[i] > o[i]
        is_dn = c[i] < o[i]
        sd = is_up if is_demand else is_dn
        if sd:
            same_dir[i] = 1
        if body <= base_body_atr_mult * ai:
            leg_base_cand[i] = 1

        imp_d = False
        imp_s = False
        if rng > 0.0 and body >= impulse_body_atr_mult * ai:
            if is_up and ((c[i] - l[i]) / rng) >= impulse_close_range_pct:
                imp_d = True
            if is_dn and ((h[i] - c[i]) / rng) >= impulse_close_range_pct:
                imp_s = True
        if (is_demand and imp_d) or ((not is_demand) and imp_s):
            imp_mask[i] = 1

        if new_base and (not imp_d) and (not imp_s):
            if rng <= 0.0:
                v2_base_cand[i] = 1
            elif rng <= base_candle_max_range_atr * ai:
                if true_wick_half_body:
                    wt = body <= base_body_range_frac * rng
                else:
                    wt = (rng - body) > base_wick_to_body * body
                if wt or (body <= base_body_atr_mult * ai):
                    v2_base_cand[i] = 1

    # Estimate max possible zones <= n
    out_prox = np.empty(n, dtype=np.float64)
    out_dist = np.empty(n, dtype=np.float64)
    out_bs = np.empty(n, dtype=np.int64)
    out_be = np.empty(n, dtype=np.int64)
    out_ls = np.empty(n, dtype=np.int64)
    out_le = np.empty(n, dtype=np.int64)
    out_fresh = np.empty(n, dtype=np.uint8)
    out_tested = np.empty(n, dtype=np.int64)
    out_strong = np.empty(n, dtype=np.uint8)
    out_bcnt = np.empty(n, dtype=np.int64)
    out_brng = np.empty(n, dtype=np.float64)
    out_lrng = np.empty(n, dtype=np.float64)
    out_exc = np.empty(n, dtype=np.int64)
    out_gap = np.empty(n, dtype=np.uint8)
    out_str = np.empty(n, dtype=np.int64)
    out_atr = np.empty(n, dtype=np.float64)
    out_odist = np.empty(n, dtype=np.float64)
    out_onudge = np.empty(n, dtype=np.uint8)
    cnt = 0

    idx_buf = np.empty(80, dtype=np.int64)
    i = 0
    while i < n:
        if imp_mask[i] == 0:
            i += 1
            continue
        leg_start = i
        leg_end = i
        while leg_end + 1 < n and imp_mask[leg_end + 1] == 1 and (leg_end - leg_start + 1) < max_leg_candles:
            leg_end += 1
        j = leg_start - 1
        while j >= 0 and (leg_end - j + 1) <= max_leg_candles:
            if not np.isfinite(atr[j]):
                break
            if same_dir[j] == 1 and leg_base_cand[j] == 0:
                leg_start = j
                j -= 1
            else:
                break
        i = leg_end + 1

        if leg_start == 0:
            continue

        atr_idx_ref = (leg_start - 1) if (pre_breakout_atr and leg_start > 0) else leg_start
        ref_atr = atr[atr_idx_ref]

        if new_base:
            run_len = 0
            jj = leg_start - 1
            while jj >= 0 and run_len < 80:
                if v2_base_cand[jj] == 0:
                    break
                idx_buf[run_len] = jj
                run_len += 1
                jj -= 1
            if run_len == 0 or run_len > max_base_candles:
                continue
            full_base_count = run_len
            use_n = line_candles if (line_candles > 0 and line_candles < run_len) else run_len
            ext = base_extension_atr_mult * ref_atr if np.isfinite(ref_atr) else 1e30
            lo_r = 1e30
            hi_r = -1e30
            base_start = idx_buf[0]
            base_end = idx_buf[0]
            for k in range(use_n):
                bidx = idx_buf[k]
                nlo = l[bidx] if k == 0 or l[bidx] < lo_r else lo_r
                nhi = h[bidx] if k == 0 or h[bidx] > hi_r else hi_r
                if k > 0 and ((nhi - nlo) - (hi_r - lo_r)) > ext:
                    break
                lo_r = nlo
                hi_r = nhi
                if bidx < base_start:
                    base_start = bidx
                if bidx > base_end:
                    base_end = bidx
        else:
            ext_cap = base_extension_atr_mult * ref_atr if np.isfinite(ref_atr) else 1e30
            single_cap = base_candle_max_range_atr_mult * ref_atr if np.isfinite(ref_atr) else 1e30
            run_len = 0
            lo_r = 1e30
            hi_r = -1e30
            jj = leg_start - 1
            base_start = jj
            base_end = jj
            while jj >= 0 and run_len < max_base_candles:
                if leg_base_cand[jj] == 0:
                    break
                if (h[jj] - l[jj]) > single_cap:
                    break
                nlo = l[jj] if run_len == 0 or l[jj] < lo_r else lo_r
                nhi = h[jj] if run_len == 0 or h[jj] > hi_r else hi_r
                if run_len > 0 and ((nhi - nlo) - (hi_r - lo_r)) > ext_cap:
                    break
                lo_r = nlo
                hi_r = nhi
                if run_len == 0:
                    base_start = jj
                    base_end = jj
                else:
                    if jj < base_start:
                        base_start = jj
                    if jj > base_end:
                        base_end = jj
                run_len += 1
                jj -= 1
            if run_len == 0:
                continue
            full_base_count = run_len

        has_gap_atr = np.isfinite(ref_atr) and abs(o[leg_start] - c[leg_start - 1]) > legout_gap_atr_mult * ref_atr
        strong_legout = (leg_end > leg_start) or has_gap_atr
        gap_out = (o[leg_start] > h[base_end]) if is_demand else (o[leg_start] < l[base_end])
        exciting = 0
        for k in range(leg_start, leg_end + 1):
            if imp_mask[k] == 1:
                exciting += 1
        strength = 2 if (gap_out or exciting >= 2) else (1 if exciting == 1 else 0)

        distal_buf = (distal_buffer_atr_mult * ref_atr) if np.isfinite(ref_atr) else 0.0
        b_hmax = h[base_start]
        b_lmin = l[base_start]
        b_bmax = o[base_start] if o[base_start] >= c[base_start] else c[base_start]
        b_bmin = o[base_start] if o[base_start] <= c[base_start] else c[base_start]
        for k in range(base_start + 1, base_end + 1):
            if h[k] > b_hmax:
                b_hmax = h[k]
            if l[k] < b_lmin:
                b_lmin = l[k]
            hi_b = o[k] if o[k] >= c[k] else c[k]
            lo_b = o[k] if o[k] <= c[k] else c[k]
            if hi_b > b_bmax:
                b_bmax = hi_b
            if lo_b < b_bmin:
                b_bmin = lo_b

        use_w2w = strong_legout and allow_wick_to_wick
        if is_demand:
            proximal = b_hmax if use_w2w else b_bmax
            distal = b_lmin - distal_buf
        else:
            proximal = b_lmin if use_w2w else b_bmin
            distal = b_hmax + distal_buf

        osler_dist = np.nan
        osler_nudge = 0
        if osler_cushion and np.isfinite(ref_atr) and ref_atr > 0.0:
            distal, osler_dist, osler_nudge = _apply_osler_jit(distal, ref_atr, is_demand, osler_near_atr, osler_max_add_atr)

        if require_legout_beyond_legin and (base_start - 1) >= 0:
            legin_idx = base_start - 1
            if is_demand and c[leg_end] <= h[legin_idx]:
                continue
            if (not is_demand) and c[leg_end] >= l[legin_idx]:
                continue

        leg_rng = (h[leg_end] - l[leg_start]) if is_demand else (h[leg_start] - l[leg_end])
        if leg_rng <= 0.0:
            continue
        base_rng = b_hmax - b_lmin
        if base_rng > max_base_range_to_leg_range * leg_rng:
            continue

        atr_valid_ref = atr[leg_start - 1] if (pre_breakout_atr and leg_start > 0) else atr[leg_end]
        if not np.isfinite(atr_valid_ref):
            continue
        dep_tol = departure_tolerance_atr_mult * atr_valid_ref
        clean_dep = True
        if is_demand:
            for k in range(leg_start, leg_end + 1):
                if l[k] < distal - dep_tol:
                    clean_dep = False
                    break
        else:
            for k in range(leg_start, leg_end + 1):
                if h[k] > distal + dep_tol:
                    clean_dep = False
                    break
        if not clean_dep:
            continue

        zone_width = abs(proximal - distal)
        if zone_width < min_zone_width_atr_mult * atr_valid_ref:
            continue

        if legout_beyond_base_wick:
            if is_demand and c[leg_end] <= b_hmax:
                continue
            if (not is_demand) and c[leg_end] >= b_lmin:
                continue

        if reject_base_drift > 0.0 and np.isfinite(ref_atr) and ref_atr > 0.0:
            d = (c[base_end] - c[base_start]) / ref_atr
            if (d if is_demand else -d) >= reject_base_drift:
                continue

        fresh = 1
        tested_idx = -1
        for k in range(leg_end + 1, n):
            if is_demand:
                if l[k] <= proximal:
                    fresh = 0
                    tested_idx = k
                    break
            else:
                if h[k] >= proximal:
                    fresh = 0
                    tested_idx = k
                    break

        out_prox[cnt] = proximal
        out_dist[cnt] = distal
        out_bs[cnt] = base_start
        out_be[cnt] = base_end
        out_ls[cnt] = leg_start
        out_le[cnt] = leg_end
        out_fresh[cnt] = fresh
        out_tested[cnt] = tested_idx
        out_strong[cnt] = 1 if strong_legout else 0
        out_bcnt[cnt] = full_base_count
        out_brng[cnt] = base_rng
        out_lrng[cnt] = leg_rng
        out_exc[cnt] = exciting
        out_gap[cnt] = 1 if gap_out else 0
        out_str[cnt] = strength
        out_atr[cnt] = ref_atr
        out_odist[cnt] = osler_dist
        out_onudge[cnt] = osler_nudge
        cnt += 1

    return (
        out_prox[:cnt], out_dist[:cnt], out_bs[:cnt], out_be[:cnt], out_ls[:cnt], out_le[:cnt],
        out_fresh[:cnt], out_tested[:cnt], out_strong[:cnt], out_bcnt[:cnt], out_brng[:cnt],
        out_lrng[:cnt], out_exc[:cnt], out_gap[:cnt], out_str[:cnt], out_atr[:cnt],
        out_odist[:cnt], out_onudge[:cnt],
    )


@njit(cache=True)
def dynamic_replay_scan_jit(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    start_idx: int,
    end_idx: int,
    is_demand: bool,
    entry: float,
    stop: float,
    target: float,
    be_trigger_r: float,
    be_lock_r: float,
    scale_out_r: float,
    scale_frac: float,
    max_hold_bars: int,
    gap_slippage_pct: float,
):
    """Compiled Kaminski-Lo path-dependent exit scan over bars [start_idx, end_idx).

    Conservative rule:
      - Fill occurs at first bar reaching `entry` (open if gapped through entry).
      - On the fill bar itself, only static stop is active (ambiguous fill-bar target
        falls back to standard O-H-L-C / 1m replay caller via return code 3 = AMBIGUOUS).
      - After fill bar, dynamic breakeven ratchet / scale-out checks apply strictly from
        prior completed bars' excursions (no intra-bar stop-ratchet lookahead!).

    Returns (code, fill_idx, fill_px, exit_idx, exit_px, realized_r, gap_fill):
      code: 0=NOFILL, 1=WIN, 2=LOSS, 3=AMBIGUOUS_NEED_1M, 4=OPEN
    """
    risk = abs(entry - stop)
    if risk <= 0.0 or start_idx >= end_idx:
        return 0, -1, 0.0, -1, 0.0, 0.0, 0

    sign = 1.0 if is_demand else -1.0
    fill_idx = -1
    for k in range(start_idx, end_idx):
        if is_demand and l[k] <= entry:
            fill_idx = k
            break
        if (not is_demand) and h[k] >= entry:
            fill_idx = k
            break
    if fill_idx < 0:
        return 0, -1, 0.0, -1, 0.0, 0.0, 0

    gap = (o[fill_idx] < entry) if is_demand else (o[fill_idx] > entry)
    fill_px = o[fill_idx] if gap else entry

    s0 = (l[fill_idx] <= stop) if is_demand else (h[fill_idx] >= stop)
    t0 = (h[fill_idx] >= target) if is_demand else (l[fill_idx] <= target)
    gap_beyond_stop = gap and ((o[fill_idx] <= stop) if is_demand else (o[fill_idx] >= stop))
    if gap_beyond_stop or t0:
        return 3, fill_idx, fill_px, fill_idx, 0.0, 0.0, (1 if gap else 0)
    if s0:
        return 2, fill_idx, fill_px, fill_idx, stop, sign * (stop - fill_px) / risk, (1 if gap else 0)

    cur_stop = stop
    scaled_done = False
    locked_r = 0.0
    rem_weight = 1.0
    be_px = entry + sign * be_lock_r * risk
    trig_be_px = entry + sign * be_trigger_r * risk
    scale_px = entry + sign * scale_out_r * risk

    # Check if fill bar already closed favorably past trigger/scale without hitting target
    if be_trigger_r > 0.0:
        if (is_demand and c[fill_idx] >= trig_be_px) or ((not is_demand) and c[fill_idx] <= trig_be_px):
            cur_stop = be_px if ((is_demand and be_px > cur_stop) or ((not is_demand) and be_px < cur_stop)) else cur_stop

    limit = end_idx
    if max_hold_bars > 0 and (fill_idx + max_hold_bars + 1) < limit:
        limit = fill_idx + max_hold_bars + 1

    for j in range(fill_idx + 1, limit):
        gap_s = (o[j] <= cur_stop) if is_demand else (o[j] >= cur_stop)
        gap_t = (o[j] >= target) if is_demand else (o[j] <= target)
        if gap_s:
            ex = o[j] * (1.0 - gap_slippage_pct) if is_demand else o[j] * (1.0 + gap_slippage_pct)
            rr = locked_r + rem_weight * (sign * (ex - fill_px) / risk)
            return (1 if rr > 0 else 2), fill_idx, fill_px, j, ex, rr, (1 if gap else 0)
        if gap_t:
            rr = locked_r + rem_weight * (sign * (target - fill_px) / risk)
            return 1, fill_idx, fill_px, j, target, rr, (1 if gap else 0)

        hit_s = (l[j] <= cur_stop) if is_demand else (h[j] >= cur_stop)
        hit_t = (h[j] >= target) if is_demand else (l[j] <= target)
        if hit_s and hit_t:
            return 3, fill_idx, fill_px, j, 0.0, 0.0, (1 if gap else 0)
        if hit_s:
            rr = locked_r + rem_weight * (sign * (cur_stop - fill_px) / risk)
            return (1 if rr > 0 else 2), fill_idx, fill_px, j, cur_stop, rr, (1 if gap else 0)
        if hit_t:
            rr = locked_r + rem_weight * (sign * (target - fill_px) / risk)
            return 1, fill_idx, fill_px, j, target, rr, (1 if gap else 0)

        # Partial scale-out check (only if neither stop nor final target hit on bar j)
        if scale_out_r > 0.0 and (not scaled_done):
            hit_sc = (h[j] >= scale_px) if is_demand else (l[j] <= scale_px)
            if hit_sc:
                locked_r += scale_frac * (sign * (scale_px - fill_px) / risk)
                rem_weight = 1.0 - scale_frac
                scaled_done = True
                # Move stop on remainder to breakeven (+be_lock_r) for bars j+1..
                if (is_demand and be_px > cur_stop) or ((not is_demand) and be_px < cur_stop):
                    cur_stop = be_px

        # Ratchet breakeven stop for bars j+1.. once bar j exceeds trigger
        if be_trigger_r > 0.0:
            hit_be = (h[j] >= trig_be_px) if is_demand else (l[j] <= trig_be_px)
            if hit_be:
                if (is_demand and be_px > cur_stop) or ((not is_demand) and be_px < cur_stop):
                    cur_stop = be_px

    if max_hold_bars > 0 and limit < end_idx:
        ex = c[limit - 1]
        rr = locked_r + rem_weight * (sign * (ex - fill_px) / risk)
        return (1 if rr > 0 else 2), fill_idx, fill_px, limit - 1, ex, rr, (1 if gap else 0)

    return 4, fill_idx, fill_px, -1, 0.0, 0.0, (1 if gap else 0)
