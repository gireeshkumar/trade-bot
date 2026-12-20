import numpy as np

from backtest.costs import NO_COSTS
from backtest.ut_only import UTParams, resample, run_ut, ut_signals
from helpers import make_day


def test_reverses_and_squares_off():
    closes = list(np.linspace(100, 130, 25)) + list(np.linspace(129, 90, 25)) + [90] * 25
    d = make_day("2026-01-06", closes, spread=0.5)
    p = UTParams(key=1.0, atr_period=3)
    r = run_ut(ut_signals(d, p), p, NO_COSTS)
    t = r.trades
    assert len(t) >= 1
    assert set(t.reason) <= {"reverse", "eod"}
    assert t.exit_time.max().time().strftime("%H:%M") <= "15:15"
    # never two positions at once: each entry is at/after previous exit
    assert (t.entry_time.iloc[1:].values >= t.exit_time.iloc[:-1].values).all()


def test_resample_15min_has_25_bars():
    d = make_day("2026-01-06", np.linspace(100, 110, 75))
    r = resample(d, "15min")
    assert len(r) == 25 and r.index[0].strftime("%H:%M") == "09:15"
    assert r.high.iloc[0] == d.high.iloc[:3].max()
