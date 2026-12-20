import numpy as np
import pandas as pd

from tradebot import indicators as ind
from helpers import make_day


def test_rma_matches_wilder():
    x = pd.Series([1.0, 2, 3, 4, 5, 6])
    r = ind.rma(x, 3)
    assert np.isnan(r.iloc[1])
    assert r.iloc[2] == 2.0
    assert np.isclose(r.iloc[3], (4 + 2 * 2.0) / 3)
    assert np.isclose(r.iloc[4], (5 + 2 * r.iloc[3]) / 3)


def test_true_range_uses_prev_close():
    df = pd.DataFrame({"high": [10.0, 12], "low": [9.0, 11.5], "close": [9.5, 12]})
    tr = ind.true_range(df.high, df.low, df.close)
    assert tr.tolist() == [1.0, 2.5]


def test_vwap_volume_weighted_and_resets_daily():
    d1 = make_day("2026-01-05", [100, 110], spread=0, volume=[1, 3])
    d2 = make_day("2026-01-06", [200, 200], spread=0, volume=[5, 5])
    df = pd.concat([d1, d2])
    v = ind.session_vwap(df)
    tp = (df.high + df.low + df.close) / 3
    assert np.isclose(v.iloc[1], (tp.iloc[0] * 1 + tp.iloc[1] * 3) / 4)
    assert np.isclose(v.iloc[2], tp.iloc[2])  # reset on new day


def test_vwap_equal_weight_when_no_volume():
    df = make_day("2026-01-05", [100, 110, 120], spread=0)
    v = ind.session_vwap(df)
    tp = (df.high + df.low + df.close) / 3
    assert np.isclose(v.iloc[2], tp.mean())


def test_ut_bot_stop_trails_up_and_flips():
    close = pd.Series([100.0, 101, 102, 103, 90])
    atr = pd.Series([1.0] * 5)
    s = ind.ut_bot_stop(close, atr, key=2.0)
    # first bar: close > 0 and prev close NaN -> close - nLoss
    assert s.iloc[0] == 98.0
    assert s.iloc[1] == 99.0 and s.iloc[2] == 100.0 and s.iloc[3] == 101.0
    # crash below stop flips to close + nLoss
    assert s.iloc[4] == 92.0
