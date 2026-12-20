"""Signal rules of the Pine strategy "Nifty ORB + VWAP + UT (backtest)".

compute_signals() is position-agnostic: it says where a setup exists on the
close of each 5-minute bar. Trade bookkeeping (one position at a time, max
trades per day, daily loss cap, stops, targets, square-off) belongs to the
caller: the backtest engine or the live bot.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import time

import numpy as np
import pandas as pd

from . import indicators as ind

IST = "Asia/Kolkata"


@dataclass(frozen=True)
class StrategyParams:
    # Sessions (IST); start inclusive, end exclusive, compared with bar start time
    or_start: time = time(9, 15)
    or_end: time = time(9, 30)
    trade_start: time = time(9, 30)
    trade_end: time = time(14, 30)
    exit_time: time = time(15, 15)  # flat by this time
    # Sizing
    lots: int = 1
    lot_size: int = 65  # NSE Nifty lot size from 30 Dec 2025
    # UT Bot
    ut_key: float = 1.0
    ut_atr_period: int = 10
    require_fresh_ut: bool = False
    # Risk
    atr_period: int = 14
    sl_mult: float = 1.5
    rr: float = 1.5
    max_or_pct: float = 0.6
    max_trades: int = 2
    max_day_loss: float = 3000.0  # INR

    def __post_init__(self):
        # Accept "HH:MM" strings as well as datetime.time for session fields.
        for f in ("or_start", "or_end", "trade_start", "trade_end", "exit_time"):
            v = getattr(self, f)
            if isinstance(v, str):
                hh, mm = v.split(":")
                object.__setattr__(self, f, time(int(hh), int(mm)))

    @property
    def qty(self) -> int:
        return self.lots * self.lot_size

    def to_dict(self) -> dict:
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, time):
                d[k] = v.strftime("%H:%M")
        return d


def _in_window(t: pd.Index, start: time, end: time) -> np.ndarray:
    return np.asarray((t >= start) & (t < end))


def compute_signals(df: pd.DataFrame, params: StrategyParams = StrategyParams()) -> pd.DataFrame:
    """Compute indicator columns and long/short setups on bar close.

    df: 5-minute bars, tz-aware Asia/Kolkata DatetimeIndex (bar start time),
        columns open/high/low/close and optionally volume.
    Returns a copy of df with columns: or_high, or_low, or_ok, vwap, ut_stop,
    atr, ut_buy, ut_sell, long_setup, short_setup, in_trade_window.
    long_setup/short_setup do NOT include the entry-window check; combine
    with in_trade_window yourself.
    """
    if df.index.tz is None:
        raise ValueError("df index must be tz-aware (Asia/Kolkata)")
    out = df.copy()
    tod = out.index.tz_convert(IST).time
    tod = pd.Index(tod)
    day = out.index.tz_convert(IST).normalize()

    # Opening range: first bar of the day seeds it, OR-window bars extend it.
    in_or = _in_window(tod, params.or_start, params.or_end)
    first_bar = ~pd.Series(day, index=out.index).duplicated().to_numpy()
    seed = in_or | first_bar
    hi = out["high"].where(seed)
    lo = out["low"].where(seed)
    out["or_high"] = hi.groupby(day).cummax().groupby(day).ffill()
    out["or_low"] = lo.groupby(day).cummin().groupby(day).ffill()
    rng_pct = (out["or_high"] - out["or_low"]) / out["close"] * 100
    out["or_ok"] = out["or_high"].notna() & out["or_low"].notna() & (rng_pct <= params.max_or_pct)

    out["vwap"] = ind.session_vwap(out)
    out["atr"] = ind.atr(out, params.atr_period)
    ut_atr = ind.atr(out, params.ut_atr_period)
    out["ut_stop"] = ind.ut_bot_stop(out["close"], ut_atr, params.ut_key)

    c, s = out["close"], out["ut_stop"]
    out["ut_buy"] = (c > s) & (c.shift(1) <= s.shift(1))
    out["ut_sell"] = (c < s) & (c.shift(1) >= s.shift(1))
    ut_long = out["ut_buy"] if params.require_fresh_ut else (c > s)
    ut_short = out["ut_sell"] if params.require_fresh_ut else (c < s)

    out["in_trade_window"] = _in_window(tod, params.trade_start, params.trade_end)
    # Entry window, trades/day and position state are left to the caller.
    base = out["or_ok"] & out["vwap"].notna() & out["atr"].notna()
    out["long_setup"] = base & (c > out["or_high"]) & (c > out["vwap"]) & ut_long
    out["short_setup"] = base & (c < out["or_low"]) & (c < out["vwap"]) & ut_short
    return out
