"""Indicators matching TradingView's built-ins used by the Pine strategy.

- atr(): ta.atr, i.e. Wilder's RMA of true range (seeded with an SMA).
- session_vwap(): ta.vwap(hlc3), anchored to each trading day.
- ut_bot_stop(): the UT Bot ATR trailing stop from the Pine script.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    tr.iloc[0] = high.iloc[0] - low.iloc[0]  # Pine: first bar TR = high - low
    return tr


def rma(x: pd.Series, length: int) -> pd.Series:
    """Wilder's moving average (ta.rma): SMA seed, then alpha = 1/length."""
    vals = x.to_numpy(dtype=float)
    out = np.full(len(vals), np.nan)
    if len(vals) >= length:
        out[length - 1] = np.nanmean(vals[:length])
        alpha = 1.0 / length
        for i in range(length, len(vals)):
            out[i] = alpha * vals[i] + (1 - alpha) * out[i - 1]
    return pd.Series(out, index=x.index)


def atr(df: pd.DataFrame, length: int) -> pd.Series:
    return rma(true_range(df["high"], df["low"], df["close"]), length)


def session_vwap(df: pd.DataFrame) -> pd.Series:
    """Daily-anchored VWAP of hlc3 (ta.vwap(hlc3)).

    If the volume column is missing, all-NaN or all-zero for a day (spot index
    data before 2026), equal weights are used for that day, i.e. the running
    average of hlc3. That is a proxy; see docs/backtest_results.md.
    """
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    day = df.index.normalize()
    if "volume" in df.columns:
        vol = df["volume"].astype(float).fillna(0.0)
    else:
        vol = pd.Series(0.0, index=df.index)
    day_vol = vol.groupby(day).transform("sum")
    w = vol.where(day_vol > 0, 1.0)
    num = (tp * w).groupby(day).cumsum()
    den = w.groupby(day).cumsum()
    return num / den


def ut_bot_stop(close: pd.Series, atr_series: pd.Series, key: float) -> pd.Series:
    """UT Bot ATR trailing stop, line for line with the Pine version.

    Pine uses nz() so NaN ATR (warm-up) makes nLoss NaN and the stop NaN; we
    mirror that by treating a NaN stop as 0 on the next bar (nz(stopUT[1])).
    """
    c = close.to_numpy(dtype=float)
    n_loss = key * atr_series.to_numpy(dtype=float)
    out = np.zeros(len(c))
    for i in range(len(c)):
        prev = out[i - 1] if i > 0 and not np.isnan(out[i - 1]) else 0.0
        prev_c = c[i - 1] if i > 0 else np.nan
        nl = n_loss[i]
        if c[i] > prev and prev_c > prev:
            out[i] = max(prev, c[i] - nl)
        elif c[i] < prev and prev_c < prev:
            out[i] = min(prev, c[i] + nl)
        elif c[i] > prev:
            out[i] = c[i] - nl
        else:
            out[i] = c[i] + nl
    return pd.Series(out, index=close.index)


def session_bars(mins: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """N-minute candles that restart at 09:15 every day (as TradingView draws them), indexed by
    candle CLOSE time. 75 minutes gives 10:30, 11:45, 13:00, 14:15 and 15:30.

    A plain `resample("75min")` must not be used: a day is not a whole number of 75-minute
    steps, so its candle boundaries slide by 15 minutes from one day to the next.
    """
    t = mins.index
    since_open = (t.hour * 60 + t.minute) - (9 * 60 + 15)
    d = mins[(since_open >= 0) & (since_open < 375)]
    since_open = since_open[(since_open >= 0) & (since_open < 375)]
    close_time = d.index.normalize() + pd.to_timedelta(9 * 60 + 15 + (since_open // minutes + 1) * minutes, unit="min")
    close_time = close_time.where(close_time <= d.index.normalize() + pd.Timedelta(hours=15, minutes=30),
                                  d.index.normalize() + pd.Timedelta(hours=15, minutes=30))
    return d.groupby(close_time).agg({"open": "first", "high": "max", "low": "min", "close": "last"})
