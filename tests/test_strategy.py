import numpy as np
import pandas as pd

from tradebot.strategy import StrategyParams, compute_signals
from helpers import make_day


def breakout_day(date="2026-01-06"):
    # OR bars 09:15-09:25 around 100, then a steady climb
    closes = [100, 101, 100] + list(np.linspace(101, 130, 72))
    return make_day(date, closes, spread=1.0)


def test_opening_range_from_first_three_bars():
    s = compute_signals(breakout_day(), StrategyParams(atr_period=2, ut_atr_period=2))
    assert s.or_high.iloc[5] == 102.0  # max high of 09:15-09:25 bars
    assert s.or_low.iloc[5] == 99.0


def test_long_setup_on_breakout_not_before_window():
    p = StrategyParams(atr_period=2, ut_atr_period=2, max_or_pct=5)
    s = compute_signals(breakout_day(), p)
    entries = s.long_setup & s.in_trade_window
    assert entries.any()
    assert not s.short_setup.any()
    assert entries.idxmax().time() >= pd.Timestamp("09:30").time()


def test_wide_opening_range_blocks_setups():
    p = StrategyParams(atr_period=2, ut_atr_period=2, max_or_pct=0.1)
    s = compute_signals(breakout_day(), p)
    assert not s.long_setup.any()


def test_string_session_times_accepted():
    p = StrategyParams(or_start="09:15", or_end="09:30", trade_end="11:00")
    assert p.trade_end.hour == 11 and p.or_end.minute == 30


def test_requires_tz_aware_index():
    df = breakout_day().tz_localize(None)
    try:
        compute_signals(df)
    except ValueError:
        return
    raise AssertionError("expected ValueError")
