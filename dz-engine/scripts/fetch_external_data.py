"""Download and verify free external Yahoo Finance daily OHLCV+Volume, macro series, and Q4 2026 live bars."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from data import load_raw_frame, load_universe  # noqa: E402
from external_data import (  # noqa: E402
    EXT_DAILY_DIR,
    EXT_LIVE_DIR,
    EXTENDED_FRAMES_DIR,
    build_extended_2026q4_frames,
    fetch_macro_series,
    fetch_universe_daily_yf,
    fetch_universe_live_q4_2026,
    load_yf_daily,
)


def main():
    t0 = time.perf_counter()
    print("[1/4] Fetching 8 Macro / India VIX / FX / Commodity daily series...")
    macro = fetch_macro_series(force=False)
    for k, df in sorted(macro.items()):
        print(f"  {k:10s}: n={len(df):4d}  {df['timestamp'].min().date()} -> {df['timestamp'].max().date()}")

    tickers = load_universe()
    print(f"\n[2/4] Fetching Yahoo Finance Daily OHLCV + Volume + Splits for {len(tickers)} tickers...")
    ok_d, fail_d = fetch_universe_daily_yf(tickers, max_workers=8, force=False)
    print(f"  Daily YF complete: ok={ok_d}, failed={fail_d}")

    print(f"\n[3/4] Fetching Yahoo Finance Q4 2026 15m/60m bars for {len(tickers)} tickers...")
    ok_l, fail_l = fetch_universe_live_q4_2026(tickers, max_workers=8, force=False)
    print(f"  Live Q4 2026 complete: ok={ok_l}, failed={fail_l}")

    print("\n[4/4] Stitching extended_2026q4 Parquet frames & checking price agreement...")
    st = build_extended_2026q4_frames(tickers, force=False)
    print(f"  Extended stats: {st}")

    # Spot-check overlap agreement and volume health
    diffs = []
    vol_ok = 0
    for t in tickers[:100]:
        ydf = load_yf_daily(t)
        kdf = load_raw_frame(t, "1d")
        if not ydf.empty and (ydf["volume"] > 0).sum() > 20:
            vol_ok += 1
        if not ydf.empty and not kdf.empty:
            m = pd.merge(kdf[["timestamp", "close"]], ydf[["timestamp", "close"]], on="timestamp", suffixes=("_k", "_y"))
            if len(m) > 20:
                diffs.append(float(((m["close_y"] - m["close_k"]).abs() / m["close_k"]).median()))
    print(f"  Sample 100 coverage: volume_ok={vol_ok}/100, median close diff={100*np.median(diffs):.4f}%")
    print(f"Total elapsed: {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
