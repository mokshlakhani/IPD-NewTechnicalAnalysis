"""Fast offline data loading, resampling, market/sector index caching, and corporate-action split detection."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FRAMES_DIR = ROOT / "data" / "cache" / "kite_frames_dit15_long"
PARQUET_DIR = ROOT / "data" / "cache" / "parquet_frames"
EXTENDED_PARQUET_DIR = PARQUET_DIR / "extended_2026q4"
HIST_CUTOFF_TS = pd.Timestamp("2026-10-01 23:59:59")
KITE_CACHE_DIR = ROOT / "data" / "cache" / "kite"
UNIVERSE_PATH = ROOT / "data" / "universe_live.json"
COLS = ["timestamp", "open", "high", "low", "close"]

_RAW_CACHE: Dict[Tuple[str, str, str], pd.DataFrame] = {}
_SPLIT_CACHE: Dict[Tuple[str, str], np.ndarray] = {}


def load_universe(skip: Optional[set] = None) -> List[str]:
    """Load the 504-ticker universe (default excludes HFCL.NS per Kite baseline rules)."""
    skip = {"HFCL.NS"} if skip is None else skip
    tickers = json.loads(UNIVERSE_PATH.read_text(encoding="utf-8"))["tickers"]
    return [t for t in tickers if t not in skip]


def _parquet_path(ticker: str, interval: str, frames_dir: Path, parquet_dir: Path = PARQUET_DIR) -> Path:
    return Path(parquet_dir) / Path(frames_dir).name / f"{ticker}__{interval}.parquet"


def has_frame(ticker: str, interval: str, frames_dir: Path = DEFAULT_FRAMES_DIR) -> bool:
    """True if either the Parquet cache or CSV cache has bars for (ticker, interval)."""
    if _parquet_path(ticker, interval, frames_dir).exists() or (Path(frames_dir) / f"{ticker}__{interval}.csv").exists():
        return True
    if Path(frames_dir).name == DEFAULT_FRAMES_DIR.name:
        return (EXTENDED_PARQUET_DIR / f"{ticker}__{interval}.parquet").exists()
    return False


def ensure_parquet_cache(
    tickers: Optional[List[str]] = None,
    intervals: Tuple[str, ...] = ("1d", "60m", "15m"),
    frames_dir: Path = DEFAULT_FRAMES_DIR,
    parquet_dir: Path = PARQUET_DIR,
) -> int:
    """Convert raw CSV frames into Snappy Parquet once for 10x faster binary loading."""
    tickers = tickers or load_universe()
    out_dir = Path(parquet_dir) / Path(frames_dir).name
    out_dir.mkdir(parents=True, exist_ok=True)
    built = 0
    for t in tickers:
        for iv in intervals:
            csv_p = Path(frames_dir) / f"{t}__{iv}.csv"
            pq_p = out_dir / f"{t}__{iv}.parquet"
            if not csv_p.exists() or pq_p.exists():
                continue
            df = pd.read_csv(csv_p, parse_dates=["timestamp"])
            df = df[COLS].sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
            for col in ("open", "high", "low", "close"):
                df[col] = df[col].astype(float)
            df.to_parquet(pq_p, index=False, compression="snappy")
            built += 1
    return built


def load_raw_frame(ticker: str, interval: str, frames_dir: Path = DEFAULT_FRAMES_DIR) -> pd.DataFrame:
    """Load a cached OHLC frame (prefers Parquet binary cache; slices extended_2026q4 for <=2026-10-01)."""
    key = (str(frames_dir), ticker, interval)
    if key not in _RAW_CACHE:
        pq_p = _parquet_path(ticker, interval, frames_dir)
        csv_p = Path(frames_dir) / f"{ticker}__{interval}.csv"
        ext_p = EXTENDED_PARQUET_DIR / f"{ticker}__{interval}.parquet"
        if pq_p.exists():
            df = pd.read_parquet(pq_p)[COLS]
            _RAW_CACHE[key] = df
        elif Path(frames_dir).name == DEFAULT_FRAMES_DIR.name and ext_p.exists():
            df = pd.read_parquet(ext_p)[COLS]
            _RAW_CACHE[key] = df[df["timestamp"] <= HIST_CUTOFF_TS].reset_index(drop=True)
        elif csv_p.exists():
            df = pd.read_csv(csv_p, parse_dates=["timestamp"])
            df = df[COLS].sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
            for col in ("open", "high", "low", "close"):
                df[col] = df[col].astype(float)
            _RAW_CACHE[key] = df
        else:
            _RAW_CACHE[key] = pd.DataFrame(columns=COLS)
    return _RAW_CACHE[key].copy()


def resample_ohlc(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Resample OHLC bars matching legacy pandas resample semantics ('W', 'ME', '2h')."""
    if df.empty:
        return df
    d = df.set_index("timestamp")
    out = d.resample(rule).agg({"open": "first", "high": "max", "low": "min", "close": "last"})
    return out.dropna().reset_index()


def build_frame(
    ticker: str,
    source: str,
    native_interval: str,
    resample_rule: Optional[str] = None,
    window: Optional[int] = None,
    frames_dir: Path = DEFAULT_FRAMES_DIR,
) -> pd.DataFrame:
    """Build HTF, trend, or LTF dataframe from local cached frames."""
    iv = "1d" if source == "daily" else native_interval
    df = load_raw_frame(ticker, iv, frames_dir=frames_dir)
    if df.empty:
        return df
    if resample_rule:
        df = resample_ohlc(df, resample_rule)
    if window and len(df) > window:
        df = df.iloc[-window:].reset_index(drop=True)
    return df


def detect_split_dates(df_daily: pd.DataFrame, log_jump_thresh: float = 0.30) -> np.ndarray:
    """Detect likely unadjusted corporate-action split/bonus dates from extreme close-to-close jumps.

    Uses |ln(close_t / close_{t-1})| > 0.30 (roughly > +35% or < -26% overnight), which
    cleanly catches 1:2 (-50%), 2:1 (+100%), and bonus discontinuities in unadjusted Kite data.
    """
    if df_daily.empty or len(df_daily) < 2:
        return np.array([], dtype="datetime64[ns]")
    c = df_daily["close"].to_numpy(dtype=float)
    valid = (c[:-1] > 0) & (c[1:] > 0)
    ratio = np.ones(len(c) - 1, dtype=float)
    ratio[valid] = c[1:][valid] / c[:-1][valid]
    jumps = np.abs(np.log(ratio)) > log_jump_thresh
    if not jumps.any():
        return np.array([], dtype="datetime64[ns]")
    ts = pd.to_datetime(df_daily["timestamp"]).dt.normalize().to_numpy(dtype="datetime64[ns]")
    return ts[1:][jumps]


def get_split_dates(ticker: str, frames_dir: Path = DEFAULT_FRAMES_DIR) -> np.ndarray:
    key = (str(frames_dir), ticker)
    if key not in _SPLIT_CACHE:
        df_d = load_raw_frame(ticker, "1d", frames_dir=frames_dir)
        _SPLIT_CACHE[key] = detect_split_dates(df_d)
    return _SPLIT_CACHE[key]


def crosses_split(split_dates: np.ndarray, start_ts, end_ts) -> bool:
    """True if any detected split/bonus date falls strictly inside (start_ts, end_ts]."""
    if len(split_dates) == 0 or start_ts is None or end_ts is None:
        return False
    s = np.datetime64(pd.Timestamp(start_ts).normalize())
    e = np.datetime64(pd.Timestamp(end_ts).normalize())
    return bool(((split_dates > s) & (split_dates <= e)).any())


def load_cached_1m_windows(symbol: str, kite_cache_dir: Path = KITE_CACHE_DIR) -> pd.DataFrame:
    """Load and concatenate all locally cached 1-minute Kite chunks for a symbol."""
    sym = symbol.replace(".NS", "")
    mdir = Path(kite_cache_dir) / sym / "minute"
    if not mdir.exists():
        return pd.DataFrame(columns=COLS)
    files = sorted(mdir.glob("*.csv"))
    if not files:
        return pd.DataFrame(columns=COLS)
    parts = [pd.read_csv(f, parse_dates=["timestamp"])[COLS] for f in files]
    parts = [p for p in parts if not p.empty]
    if not parts:
        return pd.DataFrame(columns=COLS)
    df = pd.concat(parts, ignore_index=True).drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    for col in ("open", "high", "low", "close"):
        df[col] = df[col].astype(float)
    return df


def load_index_daily(symbol_folder: str, kite_cache_dir: Path = KITE_CACHE_DIR) -> pd.DataFrame:
    """Load daily bars for a cached NSE index (e.g., 'NIFTY50', 'NIFTYIT')."""
    ddir = Path(kite_cache_dir) / symbol_folder / "day"
    if not ddir.exists():
        return pd.DataFrame(columns=COLS)
    files = sorted(ddir.glob("*.csv"))
    if not files:
        return pd.DataFrame(columns=COLS)
    parts = [pd.read_csv(f, parse_dates=["timestamp"])[COLS] for f in files]
    df = pd.concat(parts, ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.normalize()
    df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    for col in ("open", "high", "low", "close"):
        df[col] = df[col].astype(float)
    return df


def load_ticker_sector_map() -> Dict[str, str]:
    """Return mapping ticker (e.g. 'TCS.NS') -> Kite sector folder (e.g. 'NIFTYIT')."""
    from sector_map import SECTORS  # noqa: E402
    mapping: Dict[str, str] = {}
    for sector_idx, tickers_str in SECTORS.items():
        folder = sector_idx.replace(" ", "")
        for sym in tickers_str.split():
            mapping[f"{sym}.NS"] = folder
    return mapping


def load_all_sector_indices(kite_cache_dir: Path = KITE_CACHE_DIR) -> Dict[str, pd.DataFrame]:
    """Load NIFTY50 and every mapped sector daily DataFrame from local cache."""
    out: Dict[str, pd.DataFrame] = {}
    nf = load_index_daily("NIFTY50", kite_cache_dir=kite_cache_dir)
    if not nf.empty:
        out["NIFTY50"] = nf
    tmap = load_ticker_sector_map()
    for folder in sorted(set(tmap.values())):
        df = load_index_daily(folder, kite_cache_dir=kite_cache_dir)
        if not df.empty:
            out[folder] = df
    return out
