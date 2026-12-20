import numpy as np
import pandas as pd
import pytest

from tradebot.strategy import StrategyParams
from backtest.engine import run_backtest
from backtest.costs import NO_COSTS, DHAN_FUT_2026, CostModel
from helpers import make_day

P = StrategyParams(atr_period=2, ut_atr_period=2, max_or_pct=5)


def day(closes, date="2026-01-06"):
    return make_day(date, closes, spread=1.0)


def test_target_hit_long():
    closes = [100, 101, 100, 101, 103] + list(np.linspace(104, 140, 70))
    r = run_backtest(day(closes), P, NO_COSTS)
    t = r.trades.iloc[0]
    assert t.side == "long" and t.reason == "target"
    assert np.isclose(t.points, t.sl_dist * P.rr)


def test_stop_hit_after_entry_and_max_trades():
    # breakout then collapse, then breakout again; stops each time
    up = [100, 101, 100, 101, 104, 106]
    closes = up + [90] * 10 + [104, 108] + [80] * 57
    r = run_backtest(day(closes), P, NO_COSTS)
    assert (r.trades.reason == "stop").any()
    assert len(r.trades) <= P.max_trades


def test_eod_square_off_at_1515():
    # small drift up that never reaches the target
    closes = [100, 101, 100, 101, 103] + list(np.linspace(103.1, 104, 70))
    p = StrategyParams(atr_period=2, ut_atr_period=2, max_or_pct=5, sl_mult=50)
    r = run_backtest(day(closes), p, NO_COSTS)
    t = r.trades.iloc[-1]
    assert t.reason == "eod"
    assert t.exit_time.time() == pd.Timestamp("15:15").time()


def test_daily_loss_cap_halts_trading():
    up = [100, 101, 100, 101, 104, 106]
    closes = up + [60] * 10 + [104, 108, 112] + [113] * 56
    p = StrategyParams(atr_period=2, ut_atr_period=2, max_or_pct=50, max_day_loss=100)
    r = run_backtest(day(closes), p, NO_COSTS)
    assert len(r.trades) == 1


def test_costs_round_trip_current_rates():
    c = DHAN_FUT_2026.round_trip(26000, 26000, 65, long=True)
    turnover = 26000 * 65
    expected = 40 + 2 * turnover * 0.00173e-2 + 2 * turnover * 1e-6 + turnover * 0.05e-2 \
        + turnover * 0.002e-2 + 0.18 * (40 + 2 * turnover * 0.00173e-2 + 2 * turnover * 1e-6)
    assert c == pytest.approx(expected)
    assert 950 < c < 1050


def test_slippage_applied_to_entry():
    closes = [100, 101, 100, 101, 103] + list(np.linspace(104, 140, 70))
    cm = CostModel(brokerage_per_order=0, stt_sell_pct=0, exch_txn_pct=0, sebi_pct=0,
                   stamp_buy_pct=0, gst_pct=0, slippage_pts=1.0)
    d = day(closes)
    r = run_backtest(d, P, cm)
    t = r.trades.iloc[0]
    assert t.entry == pytest.approx(d.loc[t.entry_time, "open"] + 1.0)
