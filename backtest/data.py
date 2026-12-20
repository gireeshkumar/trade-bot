"""Load Nifty 50 spot index 1-minute candles and resample to 5 minutes.

Source: https://github.com/technovusin/nifty50-historical-data (MIT licence).
1-minute NIFTY 50 index OHLC from 3 Apr 2017; index volume (sum of
constituent volumes) only in the 2026 files. Timestamps are IST bar starts.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pandas as pd

REPO_URL = "https://github.com/technovusin/nifty50-historical-data.git"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
RAW_DIR = DATA_DIR / "nifty50-historical-data"
CACHE = DATA_DIR / "nifty_5min.csv.gz"
IST = "Asia/Kolkata"


def fetch_raw(raw_dir: Path = RAW_DIR) -> Path:
    """Shallow-clone (or update) the source repo into data/."""
    raw_dir.parent.mkdir(parents=True, exist_ok=True)
    if (raw_dir / ".git").exists():
        subprocess.run(["git", "-C", str(raw_dir), "pull", "--ff-only", "-q"], check=True)
    else:
        subprocess.run(["git", "clone", "-q", "--depth", "1", REPO_URL, str(raw_dir)], check=True)
    return raw_dir


def load_1min(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    files = sorted((raw_dir / "1min").glob("*/NIFTY50_1min_*.csv"))
    if not files:
        raise FileNotFoundError(f"no 1-minute CSVs under {raw_dir}/1min; run fetch_raw()")
    frames = []
    for f in files:
        d = pd.read_csv(f)
        d.columns = [c.lower() for c in d.columns]
        if "volume" not in d.columns:
            d["volume"] = float("nan")
        frames.append(d[["timestamp", "open", "high", "low", "close", "volume"]])
    df = pd.concat(frames, ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(IST)
    df = df.drop_duplicates("timestamp").set_index("timestamp").sort_index()
    return df


def resample_5min(df1: pd.DataFrame) -> pd.DataFrame:
    """5-minute bars labelled by start time, regular session 09:15-15:30 only.

    Drops special sessions (e.g. Muhurat trading) and days with fewer than 70
    of the 75 regular 5-minute bars.
    """
    t = df1.index.time
    reg = df1[(t >= pd.Timestamp("09:15").time()) & (t < pd.Timestamp("15:30").time())]
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    rs = reg.resample("5min", origin="start_day", offset="15min", label="left", closed="left")
    out = rs.agg(agg)
    out["volume"] = rs["volume"].sum(min_count=1)  # NaN where the source had no volume
    out = out.dropna(subset=["open"])
    counts = out.groupby(out.index.normalize())["close"].transform("size")
    first = out.groupby(out.index.normalize())["close"].transform(lambda s: s.index.min().time() == pd.Timestamp("09:15").time())
    return out[(counts >= 70) & first.astype(bool)]


def load_5min(refresh: bool = False) -> pd.DataFrame:
    if CACHE.exists() and not refresh:
        df = pd.read_csv(CACHE, index_col=0)
        df.index = pd.to_datetime(df.index, utc=True).tz_convert(IST)
        return df
    if refresh or not RAW_DIR.exists():
        fetch_raw()
    df = resample_5min(load_1min())
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(CACHE, compression="gzip")
    return df
