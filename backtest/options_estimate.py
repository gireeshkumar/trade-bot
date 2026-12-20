"""Rough re-pricing of backtest trades as ATM weekly option buys.

This is NOT an options backtest (no historical option prices here). It takes
each futures trade's underlying move and holding time and applies simple
assumptions: P&L in premium points = delta * underlying points
- theta per minute * minutes held - slippage, then option charges.
Treat the output as a direction-of-effect estimate only.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class OptionAssumptions:
    delta: float = 0.5           # ATM
    theta_pts_per_day: float = 35.0   # ATM weekly Nifty, a few days to expiry
    premium: float = 150.0       # typical ATM weekly premium (index points)
    slippage_pts: float = 0.75   # per side, in premium points (bid-ask + impact)
    brokerage_per_order: float = 20.0
    stt_sell_pct: float = 0.15   # options, on sell-side premium, from 1 Apr 2026
    exch_txn_pct: float = 0.03503  # NSE options, on premium turnover
    stamp_buy_pct: float = 0.003
    sebi_pct: float = 0.0001
    gst_pct: float = 18.0

    def charges(self, qty: int) -> float:
        t = self.premium * qty
        brk = 2 * self.brokerage_per_order
        exch = 2 * t * self.exch_txn_pct / 100
        sebi = 2 * t * self.sebi_pct / 100
        return brk + exch + sebi + t * self.stt_sell_pct / 100 + t * self.stamp_buy_pct / 100 \
            + (brk + exch + sebi) * self.gst_pct / 100


def reprice(trades: pd.DataFrame, qty: int, futures_slippage_pts: float,
            a: OptionAssumptions = OptionAssumptions()) -> pd.DataFrame:
    t = trades.copy()
    # undo futures slippage (2 fills, or 1 when the exit was a target limit)
    n_slip = 1 + (t["reason"] != "target").astype(int)
    und_pts = t["points"] + n_slip * futures_slippage_pts
    minutes = (t["exit_time"] - t["entry_time"]).dt.total_seconds() / 60 + 5
    theta = a.theta_pts_per_day / 375 * minutes
    prem_pts = a.delta * und_pts - theta - 2 * a.slippage_pts
    t["opt_gross"] = prem_pts * qty
    t["opt_costs"] = a.charges(qty)
    t["opt_net"] = t["opt_gross"] - t["opt_costs"]
    return t
