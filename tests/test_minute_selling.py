import pandas as pd
import pytest

from backtest import minute_selling as ms
from backtest.option_selling import OptionCosts

FREE = OptionCosts(brokerage=0, stt_sell_pct=0, exch_pct=0, sebi_pct=0, stamp_buy_pct=0, stt_exercise_pct=0,
                   slip_pct=0, slip_min=0)
EVE, EXP = pd.Timestamp("2026-12-21"), pd.Timestamp("2026-12-22")


def chain(spots: dict, step=50):
    """Rolling chain: 10 strikes either side of the index each minute; price = intrinsic + a flat 50
    at the money, falling 0.25 per point of distance."""
    rows = []
    for t, s in spots.items():
        atm = round(s / step) * step
        for i in range(-10, 11):
            k = atm + i * step
            for typ, g in (("CE", 1), ("PE", -1)):
                rows.append({"time": pd.Timestamp(t), "type": typ, "strike": float(k), "spot": float(s),
                             "close": max(0, g * (s - k)) + max(1.0, 50 - 0.25 * abs(s - k))})
    return pd.DataFrame(rows)


def make(spots, side=-1, settle=25000.0, **kw):
    base = {"2026-12-21 14:59": 25000, "2026-12-21 15:01": 25000}
    return ms.build_trade("NIFTY", EVE, EXP, side, settle, 25000.0, chain=chain({**base, **spots}), **kw)


def test_strikes_follow_the_straddle_and_the_trend():
    t = make({"2026-12-22 09:15": 25000})
    assert (t.typ, t.short, t.long, t.straddle) == ("CE", 25100.0, 25300.0, 100.0)
    assert t.credit == 25.0 - 1.0
    p = make({"2026-12-22 09:15": 25000}, side=1)
    assert (p.typ, p.short, p.long) == ("PE", 24900.0, 24700.0)


def test_held_trade_settles_on_the_official_close_not_the_last_minute():
    t = make({"2026-12-22 15:29": 25000}, settle=25150.0)
    r = ms.run_exit(t, ms.HOLD, FREE)
    assert r["reason"] == "settled"
    assert r["net"] == pytest.approx((24 - 50) * 65)


def test_stop_fills_one_minute_after_the_trigger():
    t = make({"2026-12-22 09:15": 25000, "2026-12-22 09:16": 25100, "2026-12-22 09:17": 25200, "2026-12-22 09:18": 25000})
    r = ms.run_exit(t, ms.Exit(touch=0), FREE)
    assert (r["reason"], r["exit_time"]) == ("stop", pd.Timestamp("2026-12-22 09:17"))
    # at 25,200: short worth 100 + 25, long worth 25
    assert r["debit"] == pytest.approx(125 - 25)


def test_overnight_gap_goes_through_the_stop():
    t = make({"2026-12-22 09:15": 25300, "2026-12-22 09:16": 25300})
    r = ms.run_exit(t, ms.Exit(spread_x=2), FREE)
    assert r["net"] == pytest.approx((24 - (200 + 1 - 50)) * 65)


def test_out_of_range_leg_is_never_worth_less_than_intrinsic():
    t = make({"2026-12-22 09:15": 25900})  # the 25100 call is 16 strikes away: Dhan has no row
    assert not t.path.s_seen.iloc[-1]
    assert t.path.s.iloc[-1] == 800


def test_hedge_beyond_range_uses_far_quote_or_is_capped():
    kw = dict(wing=6.0)
    capped = make({"2026-12-22 09:15": 25000}, **kw)
    assert (capped.hedge, capped.long) == ("capped", 25500.0)
    far = make({"2026-12-22 09:15": 25000}, far_quote=lambda typ, k: (25700.0, 0.4), **kw)
    assert (far.hedge, far.long, far.pl) == ("nse close", 25700.0, 0.4)
