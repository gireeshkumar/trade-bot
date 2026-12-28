import pandas as pd
import pytest

from tradebot import paper


def chain():
    rows = []
    for k in range(24000, 26050, 50):
        for typ in ("CE", "PE"):
            itm = max(0, 25000 - k) if typ == "CE" else max(0, k - 25000)
            mid = itm + max(1.0, 80 - abs(k - 25000) * 0.25)
            rows.append({"strike": float(k), "type": typ, "bid": mid - 0.5, "ask": mid + 0.5, "last": mid,
                         "volume": 1, "oi": 1, "iv": 10.0, "security_id": k + (typ == "PE")})
    return pd.DataFrame(rows)


def test_plan_sells_puts_in_an_uptrend_and_fills_at_bid_and_ask():
    p = paper.plan(chain(), trend=1)
    assert (p["atm"], p["straddle"], p["type"]) == (25000, 160, "PE")
    assert (p["short_strike"], p["long_strike"]) == (24850, 24550)     # 160 below, then 320 further (nearest 50)
    assert p["credit"] == pytest.approx((42.5 - 0.5) - (1.0 + 0.5))
    assert p["max_loss_rs"] == round((300 - p["credit"]) * 65)


def test_plan_sells_calls_in_a_downtrend():
    p = paper.plan(chain(), trend=-1)
    assert (p["type"], p["short_strike"], p["long_strike"]) == ("CE", 25150, 25450)


@pytest.mark.parametrize("settle,points", [(25000, 40.5), (24850, 40.5), (24750, -59.5), (24000, -259.5)])
def test_settlement(settle, points):
    r = {**paper.plan(chain(), 1), "lots": 1, "status": "open"}
    s = paper.settle_record(r, float(settle))
    assert s["gross_rs"] == round(points * 65)
    assert s["net_rs"] < s["gross_rs"] and s["net_rs"] >= -r["max_loss_rs"] - s["charges_rs"]


def test_trend_uses_only_finished_candles():
    idx = pd.date_range("2026-12-01 09:15", periods=375, freq="1min", tz="Asia/Kolkata")
    days = [idx + pd.Timedelta(days=d) for d in (0, 1, 2, 3, 6, 7, 8)]
    i = days[0].append(days[1:])
    px = pd.Series(range(len(i)), index=i, dtype=float) + 25000
    m = pd.DataFrame({"open": px, "high": px + 1, "low": px - 1, "close": px})
    trend, bar_close, _ = paper.trend_75min(m, pd.Timestamp("2026-12-09 15:00", tz="Asia/Kolkata"))
    assert trend == 1 and bar_close == pd.Timestamp("2026-12-09 14:15", tz="Asia/Kolkata")


def test_ledger_roundtrip(tmp_path):
    f = tmp_path / "l.jsonl"
    paper.write_ledger([{"a": 1}, {"a": 2}], f)
    assert paper.read_ledger(f) == [{"a": 1}, {"a": 2}]
