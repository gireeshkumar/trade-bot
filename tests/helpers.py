import numpy as np
import pandas as pd


def make_day(date: str, closes, spread: float = 2.0, volume=None, warm_days: int = 0):
    """5-minute bars from 09:15 with open=prev close, high/low = +/- spread."""
    closes = np.asarray(closes, dtype=float)
    idx = pd.date_range(f"{date} 09:15", periods=len(closes), freq="5min", tz="Asia/Kolkata")
    opens = np.r_[closes[0], closes[:-1]]
    df = pd.DataFrame({
        "open": opens,
        "high": np.maximum(opens, closes) + spread,
        "low": np.minimum(opens, closes) - spread,
        "close": closes,
        "volume": np.nan if volume is None else volume,
    }, index=idx)
    return df
