"""Trade exit simulation on minute/15m bars with O-H-L-C intrabar resolution, offline 1m drill-down, and triple-barrier time-stop."""
import os
from pathlib import Path

import numpy as np
import pandas as pd

INTRABAR = os.environ.get("DZ_NO_INTRABAR") != "1"
DEFAULT_REPLAY_INTERVAL = "15minute"


def _first_event(o, h, l, start, demand, stop, target, fill):
    """First stop/target event at minute index >= start. Returns (label, j, exit_price, detail)."""
    n = len(o)
    if start >= n:
        return "OPEN", None, None, ""
    stop_hit = (l[start:] <= stop) if demand else (h[start:] >= stop)
    tgt_hit = (h[start:] >= target) if demand else (l[start:] <= target)
    ev = stop_hit | tgt_hit
    if not ev.any():
        return "OPEN", None, None, ""
    k = int(np.argmax(ev))
    j = start + k
    gap_stop = (o[j] <= stop) if demand else (o[j] >= stop)
    gap_tgt = (o[j] >= target) if demand else (o[j] <= target)
    if gap_stop:
        return "loss", j, float(o[j]), "gap through stop"
    if gap_tgt:
        return "win", j, float(target), "gap through target (booked at target)"
    if stop_hit[k] and tgt_hit[k]:
        return "AMBIGUOUS", j, None, "stop+target in same minute"
    if stop_hit[k]:
        return "loss", j, float(stop), ""
    return "win", j, float(target), ""


def _resolve_bar(o, h, l, c, demand, entry, stop, target, filled, fill_px, gap_slippage_pct=0.0):
    """Walk one bar along its assumed O-H-L-C path. Returns (event, exit_price, filled, fill_px, note)."""
    path = [o, h, l, c] if (h - o) < (o - l) else [o, l, h, c]
    hit_stop = (lambda px: px <= stop) if demand else (lambda px: px >= stop)
    if not filled and ((o <= entry) if demand else (o >= entry)):
        filled, fill_px = True, (o if o != entry else entry)
    if filled:
        if hit_stop(o):
            exit_px = float(o * (1.0 - gap_slippage_pct)) if demand else float(o * (1.0 + gap_slippage_pct))
            return "loss", exit_px, True, fill_px, "filled and stopped at the open (gap beyond the stop)"
        if (o >= target) if demand else (o <= target):
            return "win", float(target), True, fill_px, ""
    for a, b in zip(path[:-1], path[1:]):
        if a == b:
            continue
        down = b < a
        levels = [(entry, "entry"), (stop, "stop"), (target, "target")]
        levels = [(px, n) for px, n in levels if (min(a, b) <= px <= max(a, b))]
        levels.sort(key=lambda x: -x[0] if down else x[0])
        for px, name in levels:
            if not filled:
                if name == "entry" and (down if demand else not down):
                    filled, fill_px = True, float(entry)
            else:
                if name == "stop" and (down if demand else not down):
                    return "loss", float(stop), True, fill_px, ""
                if name == "target" and ((not down) if demand else down):
                    return "win", float(target), True, fill_px, ""
    return None, None, filled, fill_px, ""


def minute_replay(
    minute_bars,
    zone_type,
    entry,
    stop,
    target,
    scan_start,
    intrabar=False,
    max_hold_days=None,
    gap_slippage_pct=0.0,
    _arrays=None,
    max_gap_into_zone_frac=None,
):
    """Replay one trade on intraday bars using searchsorted (fast) and optional vertical time-stop."""
    demand = zone_type == "demand"
    risk = abs(entry - stop)
    sign = 1.0 if demand else -1.0
    res = dict(
        outcome="NOFILL", r=None, fill_time=None, fill_price=None, gap_fill=False,
        exit_time=None, exit_price=None, detail="", later="",
    )
    if risk <= 0:
        return res

    if _arrays is not None:
        ts_all, o_all, h_all, l_all, cl_all = _arrays
    else:
        if minute_bars.empty:
            return res
        ts_all = pd.to_datetime(minute_bars["timestamp"]).to_numpy(dtype="datetime64[ns]")
        o_all = minute_bars["open"].to_numpy(dtype=float)
        h_all = minute_bars["high"].to_numpy(dtype=float)
        l_all = minute_bars["low"].to_numpy(dtype=float)
        cl_all = minute_bars["close"].to_numpy(dtype=float)

    s_np = np.datetime64(pd.Timestamp(scan_start))
    s_idx = int(np.searchsorted(ts_all, s_np, side="left"))
    if s_idx >= len(ts_all):
        return res

    ts = ts_all[s_idx:]
    o = o_all[s_idx:]
    h = h_all[s_idx:]
    l = l_all[s_idx:]
    cl = cl_all[s_idx:]

    reach = (l <= entry) if demand else (h >= entry)
    if not reach.any():
        return res
    i = int(np.argmax(reach))
    gap = bool((o[i] < entry) if demand else (o[i] > entry))
    if max_gap_into_zone_frac is not None and gap:
        gap_depth = ((entry - o[i]) / risk) if demand else ((o[i] - entry) / risk)
        if gap_depth >= float(max_gap_into_zone_frac):
            res["detail"] = "gap_guard_skip"
            return res
    fill = float(o[i]) if gap else float(entry)
    fill_ts = pd.Timestamp(ts[i])
    res.update(outcome="OPEN", fill_time=fill_ts, fill_price=fill, gap_fill=gap)

    # Apply optional Triple-Barrier Vertical Time-Stop (truncate scan after fill_time + max_hold_days)
    end_limit = len(ts)
    v_idx = None
    if max_hold_days is not None:
        cutoff_np = np.datetime64(fill_ts + pd.Timedelta(days=float(max_hold_days)))
        c_pos = int(np.searchsorted(ts, cutoff_np, side="left"))
        if c_pos < len(ts):
            end_limit = c_pos + 1
            v_idx = c_pos

    ts_w = ts[:end_limit]
    o_w = o[:end_limit]
    h_w = h[:end_limit]
    l_w = l[:end_limit]
    cl_w = cl[:end_limit]

    def finish(label, j, exit_price, detail):
        res.update(
            outcome=label,
            exit_time=pd.Timestamp(ts_w[j]) if j is not None else None,
            exit_price=exit_price,
            detail=detail,
        )
        if label in ("win", "loss") and exit_price is not None:
            res["r"] = sign * (exit_price - fill) / risk
        return res

    def maybe_vertical_stop(out_res):
        if v_idx is not None and out_res["outcome"] == "OPEN":
            px_v = float(cl_w[v_idx])
            r_v = sign * (px_v - fill) / risk
            lab_v = "win" if r_v > 0 else "loss"
            return finish(lab_v, v_idx, px_v, "vertical time-stop")
        return out_res

    s0 = bool((l_w[i] <= stop) if demand else (h_w[i] >= stop))
    t0 = bool((h_w[i] >= target) if demand else (l_w[i] <= target))
    gap_beyond_stop = gap and bool((o_w[i] <= stop) if demand else (o_w[i] >= stop))
    if intrabar and (gap_beyond_stop or (s0 and t0) or t0):
        ev, px, flld, fpx, note = _resolve_bar(
            o_w[i], h_w[i], l_w[i], cl_w[i], demand, entry, stop, target, False, None,
            gap_slippage_pct=gap_slippage_pct,
        )
        if flld:
            fill = float(fpx)
            res.update(fill_price=fill)
        if ev:
            return finish(ev, i, px, "intra-minute path rule" + (f": {note}" if note else ""))
        lab, j, px, det = _first_event(o_w, h_w, l_w, i + 1, demand, stop, target, fill)
        if lab == "OPEN":
            return maybe_vertical_stop(res)
        if lab == "AMBIGUOUS":
            ev, px2, _, _, note = _resolve_bar(
                o_w[j], h_w[j], l_w[j], cl_w[j], demand, entry, stop, target, True, fill,
                gap_slippage_pct=gap_slippage_pct,
            )
            if ev:
                return finish(ev, j, px2, "intra-minute path rule (later bar)")
        return finish(lab, j, px, det)
    if gap_beyond_stop:
        return finish("AMBIGUOUS", i, None, "gap-fill opens beyond the stop")
    if s0 and t0:
        return finish("AMBIGUOUS", i, None, "stop+target both in fill minute")
    if t0:
        lab, j, px, det = _first_event(o_w, h_w, l_w, i + 1, demand, stop, target, fill)
        res["later"] = lab
        return finish("AMBIGUOUS", i, None, "target in fill minute (could be pre-entry)")
    if s0:
        return finish("loss", i, float(stop), "stop in fill minute")
    lab, j, px, det = _first_event(o_w, h_w, l_w, i + 1, demand, stop, target, fill)
    if lab == "OPEN":
        return maybe_vertical_stop(res)
    if lab == "AMBIGUOUS" and intrabar:
        ev, px2, _, _, note = _resolve_bar(
            o_w[j], h_w[j], l_w[j], cl_w[j], demand, entry, stop, target, True, fill,
            gap_slippage_pct=gap_slippage_pct,
        )
        if ev:
            return finish(ev, j, px2, "intra-minute path rule (later bar)")
    return finish(lab, j, px, det)


def replay_trade_offline(
    arrays_15m,
    arrays_1m,
    zone_type,
    entry,
    stop,
    target,
    scan_start,
    horizon_days=90,
    max_hold_days=None,
    gap_slippage_pct=0.0,
    be_trigger_r=0.0,
    be_lock_r=0.0,
    scale_out_r=0.0,
    scale_frac=0.5,
    max_gap_into_zone_frac=None,
):
    """Zero-API offline replay: supports static or Kaminski-Lo dynamic exits with 15m -> 1m drill-down."""
    from fast_kernels import dynamic_replay_scan_jit

    ts15 = arrays_15m[0]
    if len(ts15) == 0:
        return dict(outcome="AMBIGUOUS", decided_interval=None, reason="NO_15M_DATA",
                    r15_outcome="", no_minute_data=True, r=None, fill_time=None,
                    fill_price=None, gap_fill=False, exit_time=None, exit_price=None, detail="")

    s_ts = pd.Timestamp(scan_start)
    end_ts = s_ts + pd.Timedelta(days=horizon_days)
    end_np = np.datetime64(end_ts)
    end_idx = int(np.searchsorted(ts15, end_np, side="right"))

    # Gap-Guard check BEFORE dynamic exit scan: cancel at market open if first fill bar gaps past limit
    if max_gap_into_zone_frac is not None:
        s_idx_chk = int(np.searchsorted(ts15, np.datetime64(s_ts), side="left"))
        risk_chk = abs(entry - stop)
        if s_idx_chk < end_idx and risk_chk > 0:
            dem_chk = (zone_type == "demand")
            sub_l = arrays_15m[3][s_idx_chk:end_idx]
            sub_h = arrays_15m[2][s_idx_chk:end_idx]
            sub_o = arrays_15m[1][s_idx_chk:end_idx]
            rch = (sub_l <= entry) if dem_chk else (sub_h >= entry)
            if not rch.any():
                return dict(outcome="NOFILL", decided_interval="15minute", reason="",
                            r15_outcome="NOFILL", no_minute_data=False, r=None, fill_time=None,
                            fill_price=None, gap_fill=False, exit_time=None, exit_price=None, detail="")
            k0 = int(np.argmax(rch))
            is_gap = bool((sub_o[k0] < entry) if dem_chk else (sub_o[k0] > entry))
            if is_gap:
                gd = ((entry - sub_o[k0]) / risk_chk) if dem_chk else ((sub_o[k0] - entry) / risk_chk)
                if gd >= float(max_gap_into_zone_frac):
                    return dict(outcome="NOFILL", decided_interval="15minute", reason="",
                                r15_outcome="NOFILL", no_minute_data=False, r=None, fill_time=None,
                                fill_price=None, gap_fill=False, exit_time=None, exit_price=None, detail="gap_guard_skip")

    # If Kaminski-Lo dynamic exit parameters are active, run fast compiled dynamic scanner first
    if be_trigger_r > 0.0 or scale_out_r > 0.0:
        s_idx = int(np.searchsorted(ts15, np.datetime64(s_ts), side="left"))
        is_dem = (zone_type == "demand")
        max_bars = 0
        if max_hold_days is not None:
            max_bars = int(max_hold_days * 25)  # ~25 15m bars/trading day
        code, fi, fpx, ei, epx, rr, gf = dynamic_replay_scan_jit(
            arrays_15m[1], arrays_15m[2], arrays_15m[3], arrays_15m[4],
            s_idx, end_idx, is_dem, float(entry), float(stop), float(target),
            float(be_trigger_r), float(be_lock_r), float(scale_out_r), float(scale_frac),
            max_bars, float(gap_slippage_pct),
        )
        if code in (0, 4):
            lab = "NOFILL" if code == 0 else "OPEN"
            return dict(
                outcome=lab, decided_interval="15minute", reason="",
                r15_outcome=lab, no_minute_data=False, r=None,
                fill_time=pd.Timestamp(ts15[fi]) if fi >= 0 else None,
                fill_price=float(fpx) if fi >= 0 else None, gap_fill=bool(gf),
                exit_time=None, exit_price=None, detail="dynamic_15m",
            )
        if code in (1, 2):
            lab = "win" if code == 1 else "loss"
            return dict(
                outcome=lab, decided_interval="15minute", reason="",
                r15_outcome=lab, no_minute_data=False, r=float(rr),
                fill_time=pd.Timestamp(ts15[fi]), fill_price=float(fpx), gap_fill=bool(gf),
                exit_time=pd.Timestamp(ts15[ei]), exit_price=float(epx), detail="dynamic_15m",
            )
        # code == 3 -> AMBIGUOUS bar: try 1m drill-down with same dynamic params
        if arrays_1m is not None and len(arrays_1m[0]) > 0:
            ts1 = arrays_1m[0]
            s1_idx = int(np.searchsorted(ts1, np.datetime64(s_ts), side="left"))
            if s1_idx < len(ts1) and ts1[s1_idx] <= np.datetime64(s_ts + pd.Timedelta(days=1)):
                e1_idx = int(np.searchsorted(ts1, end_np, side="right"))
                max_1m = int(max_hold_days * 375) if max_hold_days is not None else 0
                c1, fi1, fpx1, ei1, epx1, rr1, gf1 = dynamic_replay_scan_jit(
                    arrays_1m[1], arrays_1m[2], arrays_1m[3], arrays_1m[4],
                    s1_idx, e1_idx, is_dem, float(entry), float(stop), float(target),
                    float(be_trigger_r), float(be_lock_r), float(scale_out_r), float(scale_frac),
                    max_1m, float(gap_slippage_pct),
                )
                if c1 in (1, 2):
                    lab = "win" if c1 == 1 else "loss"
                    return dict(
                        outcome=lab, decided_interval="1minute", reason="",
                        r15_outcome="AMBIGUOUS", no_minute_data=False, r=float(rr1),
                        fill_time=pd.Timestamp(ts1[fi1]), fill_price=float(fpx1), gap_fill=bool(gf1),
                        exit_time=pd.Timestamp(ts1[ei1]), exit_price=float(epx1), detail="dynamic_1m",
                    )

    sub15 = tuple(a[:end_idx] for a in arrays_15m)

    r15 = minute_replay(
        None, zone_type, entry, stop, target, s_ts,
        intrabar=False, max_hold_days=max_hold_days, gap_slippage_pct=gap_slippage_pct, _arrays=sub15,
        max_gap_into_zone_frac=max_gap_into_zone_frac,
    )
    if r15["outcome"] != "AMBIGUOUS":
        return dict(
            outcome=r15["outcome"], decided_interval="15minute", reason="",
            r15_outcome=r15["outcome"], no_minute_data=False,
            r=r15["r"], fill_time=r15["fill_time"], fill_price=r15["fill_price"],
            gap_fill=r15["gap_fill"], exit_time=r15["exit_time"], exit_price=r15["exit_price"],
            detail=r15["detail"],
        )

    # Check cached 1m bars if they cover scan_start
    if arrays_1m is not None and len(arrays_1m[0]) > 0:
        ts1 = arrays_1m[0]
        s_np = np.datetime64(s_ts)
        pos = int(np.searchsorted(ts1, s_np, side="left"))
        if pos < len(ts1) and ts1[pos] <= np.datetime64(s_ts + pd.Timedelta(days=1)):
            e1_idx = int(np.searchsorted(ts1, end_np, side="right"))
            sub1 = tuple(a[:e1_idx] for a in arrays_1m)
            r1 = minute_replay(
                None, zone_type, entry, stop, target, s_ts,
                intrabar=INTRABAR, max_hold_days=max_hold_days, gap_slippage_pct=gap_slippage_pct, _arrays=sub1,
            )
            if r1["outcome"] in ("win", "loss"):
                return dict(
                    outcome=r1["outcome"], decided_interval="1minute", reason="",
                    r15_outcome="AMBIGUOUS", no_minute_data=False,
                    r=r1["r"], fill_time=r1["fill_time"], fill_price=r1["fill_price"],
                    gap_fill=r1["gap_fill"], exit_time=r1["exit_time"], exit_price=r1["exit_price"],
                    detail=r1["detail"],
                )

    # Fallback: O-H-L-C intrabar resolution directly on 15m bar when 1m chunk is unavailable offline
    r15_intra = minute_replay(
        None, zone_type, entry, stop, target, s_ts,
        intrabar=INTRABAR, max_hold_days=max_hold_days, gap_slippage_pct=gap_slippage_pct, _arrays=sub15,
    )
    return dict(
        outcome=r15_intra["outcome"], decided_interval="15minute_intrabar",
        reason=r15_intra["detail"] if r15_intra["outcome"] == "AMBIGUOUS" else "",
        r15_outcome="AMBIGUOUS", no_minute_data=(arrays_1m is None or len(arrays_1m[0]) == 0),
        r=r15_intra["r"], fill_time=r15_intra["fill_time"], fill_price=r15_intra["fill_price"],
        gap_fill=r15_intra["gap_fill"], exit_time=r15_intra["exit_time"], exit_price=r15_intra["exit_price"],
        detail=r15_intra["detail"],
    )


def replay_trade(kite, symbol, token, zone_type, entry, stop, target, scan_start, horizon_days=90, now=None):
    """Live/cached Kite replay: 15minute replay, then 1minute drill-down if AMBIGUOUS."""
    from datetime import datetime, timedelta

    now = now or datetime.now()
    scan_start = pd.Timestamp(scan_start)
    d0 = scan_start.normalize().to_pydatetime()
    horizon = timedelta(days=horizon_days)
    out = dict(
        outcome="AMBIGUOUS", decided_interval=None, reason="", r15_outcome="", no_minute_data=False,
        r=None, fill_time=None, fill_price=None, gap_fill=False, exit_time=None, exit_price=None, detail="",
    )

    def run(interval, windows):
        bars = None
        res = None
        for a, b in windows:
            if bars is not None and a >= now:
                break
            m = kite.historical_data(token, a, b, interval, symbol=symbol)
            bars = m if bars is None else pd.concat([bars, m]).drop_duplicates("timestamp").sort_values("timestamp")
            if len(bars):
                bars["timestamp"] = pd.to_datetime(bars["timestamp"])
                if bars["timestamp"].min().normalize() > scan_start.normalize():
                    return None
                res = minute_replay(
                    bars.reset_index(drop=True), zone_type, entry, stop, target, scan_start,
                    intrabar=(INTRABAR and interval == "minute"),
                )
                if res["outcome"] not in ("OPEN", "NOFILL"):
                    return res
        return res

    def no_data(why):
        out.update(outcome="AMBIGUOUS", reason="NO_MINUTE_DATA" + (f" ({why})" if why else ""), no_minute_data=True)
        return out

    try:
        r15 = run("15minute", [(d0, d0 + horizon)])
        if r15 is None:
            return no_data("15minute")
        out["r15_outcome"] = r15["outcome"]
        if r15["outcome"] != "AMBIGUOUS":
            out.update({k: r15[k] for k in ("outcome", "r", "fill_time", "fill_price", "gap_fill", "exit_time", "exit_price", "detail")})
            out["decided_interval"] = "15minute"
            return out
        out.update({k: r15[k] for k in ("r", "fill_time", "fill_price", "gap_fill", "exit_time", "exit_price", "detail")})
        step = timedelta(days=60)
        r1 = run("minute", [(d0, d0 + step), (d0 + step, d0 + horizon)])
        if r1 is None:
            return no_data("1minute")
    except Exception as e:
        return no_data(type(e).__name__)
    out.update({k: r1[k] for k in ("outcome", "r", "fill_time", "fill_price", "gap_fill", "exit_time", "exit_price", "detail")})
    out["decided_interval"] = "1minute"
    if r1["outcome"] == "AMBIGUOUS":
        out["reason"] = r1["detail"]
    return out


def daily_replay_conservative(
    arrays_1d,
    zone_type,
    entry,
    stop,
    target,
    scan_start,
    horizon_days=120,
    max_hold_days=None,
    gap_slippage_pct=0.0015,
    max_gap_into_zone_frac=None,
):
    """Strictly conservative daily-bar replay for pre-2021 historical training-only trades.

    On any bar where both stop and target lie inside the daily High-Low range, conservatively
    assumes STOP-FIRST (never optimistic win) so historical training labels never inflate win rate.
    """
    ts_all, o_all, h_all, l_all, cl_all = arrays_1d
    res = dict(
        outcome="NOFILL", decided_interval="daily_conservative", reason="", r15_outcome="",
        no_minute_data=True, r=None, fill_time=None, fill_price=None, gap_fill=False,
        exit_time=None, exit_price=None, detail="",
    )
    risk = abs(entry - stop)
    if len(ts_all) == 0 or risk <= 0:
        return res

    demand = (zone_type == "demand")
    sign = 1.0 if demand else -1.0
    s_np = np.datetime64(pd.Timestamp(scan_start).normalize())
    s_idx = int(np.searchsorted(ts_all, s_np, side="left"))
    end_idx = int(np.searchsorted(ts_all, np.datetime64(pd.Timestamp(scan_start) + pd.Timedelta(days=horizon_days)), side="right"))
    if s_idx >= end_idx:
        return res

    fill_idx = -1
    for k in range(s_idx, end_idx):
        if (demand and l_all[k] <= entry) or ((not demand) and h_all[k] >= entry):
            fill_idx = k
            break
    if fill_idx < 0:
        return res

    gap = bool((o_all[fill_idx] < entry) if demand else (o_all[fill_idx] > entry))
    if max_gap_into_zone_frac is not None and gap:
        gd = ((entry - o_all[fill_idx]) / risk) if demand else ((o_all[fill_idx] - entry) / risk)
        if gd >= float(max_gap_into_zone_frac):
            res["detail"] = "gap_guard_skip"
            return res

    fill_px = float(o_all[fill_idx]) if gap else float(entry)
    fill_ts = pd.Timestamp(ts_all[fill_idx])
    res.update(outcome="OPEN", fill_time=fill_ts, fill_price=fill_px, gap_fill=gap)

    # Stop checked conservatively on fill bar and every subsequent bar before target
    limit = end_idx
    if max_hold_days is not None:
        cut_np = np.datetime64(fill_ts + pd.Timedelta(days=float(max_hold_days)))
        c_pos = int(np.searchsorted(ts_all, cut_np, side="left"))
        if c_pos < limit:
            limit = c_pos + 1

    for j in range(fill_idx, limit):
        gap_s = (o_all[j] <= stop) if demand else (o_all[j] >= stop)
        if gap_s:
            ex = float(o_all[j] * (1.0 - gap_slippage_pct)) if demand else float(o_all[j] * (1.0 + gap_slippage_pct))
            res.update(outcome="loss", exit_time=pd.Timestamp(ts_all[j]), exit_price=ex, r=sign * (ex - fill_px) / risk, detail="daily_gap_stop")
            return res
        hit_s = (l_all[j] <= stop) if demand else (h_all[j] >= stop)
        if hit_s:
            # Conservative stop-first even if target also inside same daily bar
            ex = float(stop)
            res.update(outcome="loss", exit_time=pd.Timestamp(ts_all[j]), exit_price=ex, r=sign * (ex - fill_px) / risk, detail="daily_stop")
            return res
        if j > fill_idx:
            hit_t = (h_all[j] >= target) if demand else (l_all[j] <= target)
            if hit_t:
                ex = float(target)
                res.update(outcome="win", exit_time=pd.Timestamp(ts_all[j]), exit_price=ex, r=sign * (ex - fill_px) / risk, detail="daily_target")
                return res

    if max_hold_days is not None and limit < end_idx:
        ex = float(cl_all[limit - 1])
        rv = sign * (ex - fill_px) / risk
        res.update(outcome="win" if rv > 0 else "loss", exit_time=pd.Timestamp(ts_all[limit - 1]), exit_price=ex, r=rv, detail="daily_vertical_stop")
    return res
