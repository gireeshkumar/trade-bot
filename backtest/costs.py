"""Dhan intraday charges for Nifty index futures, per order leg.

Rates as of Dec 2026 (verify before relying on them):
- Brokerage: Rs 20 per executed order (Dhan F&O flat fee).
- STT: 0.05% of sell-side turnover for futures (raised from 0.02% on
  1 Apr 2026, Union Budget 2026).
- NSE exchange transaction charge: 0.00173% of turnover (futures).
- SEBI turnover fee: Rs 10 per crore (0.0001%).
- Stamp duty: 0.002% of buy-side turnover.
- GST: 18% on brokerage + exchange charge + SEBI fee.

Slippage is modelled separately, in index points per market fill.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CostModel:
    brokerage_per_order: float = 20.0
    stt_sell_pct: float = 0.05
    exch_txn_pct: float = 0.00173
    sebi_pct: float = 0.0001
    stamp_buy_pct: float = 0.002
    gst_pct: float = 18.0
    slippage_pts: float = 1.0  # per market/stop fill; target (limit) fills get none

    def leg(self, price: float, qty: int, is_buy: bool) -> float:
        turnover = price * qty
        brokerage = self.brokerage_per_order
        exch = turnover * self.exch_txn_pct / 100
        sebi = turnover * self.sebi_pct / 100
        stt = 0.0 if is_buy else turnover * self.stt_sell_pct / 100
        stamp = turnover * self.stamp_buy_pct / 100 if is_buy else 0.0
        gst = (brokerage + exch + sebi) * self.gst_pct / 100
        return brokerage + exch + sebi + stt + stamp + gst

    def round_trip(self, entry: float, exit_: float, qty: int, long: bool) -> float:
        return self.leg(entry, qty, is_buy=long) + self.leg(exit_, qty, is_buy=not long)


DHAN_FUT_2026 = CostModel()
# Pre-April-2026 STT, for comparison
DHAN_FUT_OLD_STT = CostModel(stt_sell_pct=0.02)
NO_COSTS = CostModel(brokerage_per_order=0, stt_sell_pct=0, exch_txn_pct=0, sebi_pct=0,
                     stamp_buy_pct=0, gst_pct=0, slippage_pts=0)
