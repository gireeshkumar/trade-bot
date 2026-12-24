import numpy as np
import pandas as pd
import pytest

from backtest.option_selling import LOT, Market, OptionCosts, Params, pick_legs, simulate

D = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"])
FREE = OptionCosts(0, 0, 0, 0, 0, 0, 0, 0, 0)


def market(settle, trend=1.0):
    """Three sessions, one expiry on the last; ATM 20000 straddle worth 200."""
    rows = []
    for d in D[:2]:
        for k in range(19000, 21050, 50):
            dist = abs(k - 20000)
            for typ in ("CE", "PE"):
                itm = max(0, 20000 - k) if typ == "CE" else max(0, k - 20000)
                rows.append((d, D[2], float(k), typ, itm + max(1.0, 100 - dist * 0.3), 5000))
    rows.append((D[2], D[2], 20000.0, "CE", 1.0, 5000))
    o = pd.DataFrame(rows, columns=["date", "expiry", "strike", "type", "close", "contracts"])
    idx = pd.DataFrame({"nifty_close": [20000.0, 20000.0, settle]}, index=D)
    sig = pd.DataFrame({"ut15": trend, "ut75": trend, "utD": trend, "rv": 0.01}, index=D)
    m = Market(o, idx, sig)
    m.ref = 20000.0
    return m


P = Params(entry=1, exit=0, k=1.0, wing=2.0, side="ut75")


def test_legs_one_straddle_out_on_the_side_the_trend_leaves():
    legs, strad = pick_legs(market(20000), D[1], D[2], P)
    assert strad == 200
    assert [(t, k, q) for t, k, q, _ in legs] == [("PE", 19800, -1), ("PE", 19400, 1)]
    legs, _ = pick_legs(market(20000, trend=-1.0), D[1], D[2], P)
    assert [(t, k, q) for t, k, q, _ in legs] == [("CE", 20200, -1), ("CE", 20600, 1)]


@pytest.mark.parametrize("settle,points", [(20000, 39), (19800, 39), (19700, -61), (18500, -361)])
def test_settlement_pnl_and_defined_risk(settle, points):
    t = simulate(market(float(settle)), P, FREE).iloc[0]
    assert t.credit == pytest.approx(39)  # sold at 40, bought at 1
    assert t.net == pytest.approx(points * LOT)
    assert t.net >= -t.max_loss - 1e-6


def test_costs_reduce_pnl_and_match_hand_calculation():
    t = simulate(market(20000.0), P).iloc[0]
    exch = (40 + 1) * LOT * (0.03553 + 0.0001) / 100
    fees = (40 + exch) * 1.18 + 40 * LOT * 0.0015 + 1 * LOT * 0.00003
    slip = (0.4 + 0.3) * LOT
    assert t.costs == pytest.approx(fees + slip, rel=1e-6)


def test_gate_blocks_cheap_premium():
    m = market(20000.0)
    m.sig["rv"] = 0.05
    assert pick_legs(m, D[1], D[2], Params(1, 0, 1.0, 2.0, "ut75", gate=1.0)) is None


def test_ladder_with_no_trades_is_empty():
    from backtest.option_selling import PUT_LADDER, simulate_ladder
    assert simulate_ladder(market(20000.0), PUT_LADDER).empty


def test_normal_option_value_limits():
    from backtest.option_selling_review import _normal_option
    assert _normal_option(0.0, 100.0) == pytest.approx(39.894, abs=1e-3)   # ATM: sd / sqrt(2 pi)
    assert _normal_option(-50.0, 0.0) == 50.0                              # no time left: intrinsic
    assert _normal_option(500.0, 100.0) < 0.01
