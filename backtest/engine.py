"""Bar-by-bar backtest engine for the ORB + VWAP + UT Bot rules.

Execution model (differences from TradingView noted):
- Setups are read on bar close; entries fill at the next bar's open plus
  slippage (TradingView default behaviour).
- Stop and target are live from the entry bar itself (a live bot places them
  with the entry; TradingView would only arm them from the bar after).
- If a bar touches both stop and target we assume the stop hit first.
- A bar opening through the stop fills at the open (gap risk).
- Square-off at the open of the 15:15 bar, i.e. flat by 15:15 IST
  (the Pine closes on the 15:15 bar's close, so about 5 minutes later).
- Daily loss cap: after realised net P&L for the day, or realised plus open
  mark-to-market at a bar close, reaches -max_day_loss, the position is
  closed at the next open and no more trades are taken that day.
- One position at a time, at most max_trades entries per day.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from tradebot.strategy import StrategyParams, compute_signals
from .costs import CostModel, DHAN_FUT_2026


@dataclass
class Result:
    trades: pd.DataFrame
    params: StrategyParams
    costs: CostModel
    start: pd.Timestamp
    end: pd.Timestamp
    n_days: int


def run_backtest(df: pd.DataFrame, params: StrategyParams = StrategyParams(),
                 costs: CostModel = DHAN_FUT_2026, signals: pd.DataFrame | None = None,
                 start=None, end=None, stop_first: bool = True) -> Result:
    """Run on 5-minute bars. Indicators are computed on the full df (so warm-up
    uses earlier history); trades are only taken on days within [start, end].
    stop_first=False assumes the target fills first when a bar touches both
    (optimistic bound)."""
    sig = compute_signals(df, params) if signals is None else signals
    if start is not None or end is not None:
        lo = pd.Timestamp(start, tz=sig.index.tz) if start is not None else sig.index[0]
        hi = pd.Timestamp(end, tz=sig.index.tz) + pd.Timedelta(days=1) if end is not None else sig.index[-1] + pd.Timedelta(days=1)
        sig = sig[(sig.index >= lo) & (sig.index < hi)]

    idx = sig.index
    o, h, l, c = (sig[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    atr = sig["atr"].to_numpy(float)
    win = sig["in_trade_window"].to_numpy(bool)
    long_s = sig["long_setup"].to_numpy(bool) & win
    short_s = sig["short_setup"].to_numpy(bool) & win
    days = idx.normalize()
    day_codes = pd.factorize(days)[0]
    tod = idx.time
    exit_t = params.exit_time
    qty = params.qty
    slip = costs.slippage_pts
    cap = params.max_day_loss

    trades = []
    pos = 0
    entry_px = stop = target = sl_dist = 0.0
    entry_time = None
    pending = 0          # +1/-1 entry at next open
    pending_exit = None  # reason string: exit at next open
    cur_day = -1
    n_trades = 0
    day_pnl = 0.0
    halted = False

    def close_pos(i, px, reason):
        nonlocal pos, day_pnl, halted
        pts = (px - entry_px) * pos
        gross = pts * qty
        cost = costs.round_trip(entry_px, px, qty, long=pos > 0)
        net = gross - cost
        trades.append((entry_time, idx[i], "long" if pos > 0 else "short", entry_px, px,
                       sl_dist, reason, pts, gross, cost, net))
        day_pnl += net
        pos = 0
        if day_pnl <= -cap:
            halted = True

    for i in range(len(idx)):
        if day_codes[i] != cur_day:
            if pos != 0:  # should not happen: carried over a missing 15:15 bar
                close_pos(i - 1, c[i - 1], "eod")
            cur_day = day_codes[i]
            n_trades, day_pnl, halted = 0, 0.0, False
            pending, pending_exit = 0, None

        # 1) fills at this bar's open
        if pending_exit and pos != 0:
            close_pos(i, o[i] - slip * pos, pending_exit)
            pending_exit = None
        if pending != 0 and pos == 0:
            if tod[i] < exit_t:
                pos = pending
                entry_px = o[i] + slip * pos
                entry_time = idx[i]
                stop = entry_px - sl_dist * pos
                target = entry_px + sl_dist * params.rr * pos
            pending = 0
        if pos != 0 and tod[i] >= exit_t:
            close_pos(i, o[i] - slip * pos, "eod")

        # 2) stop / target inside this bar
        if pos > 0:
            if o[i] <= stop:
                close_pos(i, o[i] - slip, "stop")
            elif o[i] >= target:
                close_pos(i, o[i], "target")
            elif l[i] <= stop and (stop_first or h[i] < target):
                close_pos(i, stop - slip, "stop")
            elif h[i] >= target:
                close_pos(i, target, "target")
        elif pos < 0:
            if o[i] >= stop:
                close_pos(i, o[i] + slip, "stop")
            elif o[i] <= target:
                close_pos(i, o[i], "target")
            elif h[i] >= stop and (stop_first or l[i] > target):
                close_pos(i, stop + slip, "stop")
            elif l[i] <= target:
                close_pos(i, target, "target")

        # 3) bar-close checks
        if pos != 0:
            mtm = (c[i] - entry_px) * pos * qty - costs.round_trip(entry_px, c[i], qty, long=pos > 0)
            if day_pnl + mtm <= -cap:
                pending_exit = "loss_cap"
                halted = True
        elif not halted and n_trades < params.max_trades and not np.isnan(atr[i]):
            if long_s[i] or short_s[i]:
                # next bar must be the same day
                if i + 1 < len(idx) and day_codes[i + 1] == cur_day:
                    pending = 1 if long_s[i] else -1
                    sl_dist = atr[i] * params.sl_mult
                    n_trades += 1

    cols = ["entry_time", "exit_time", "side", "entry", "exit", "sl_dist", "reason",
            "points", "gross", "costs", "net"]
    tdf = pd.DataFrame(trades, columns=cols)
    return Result(tdf, params, costs, idx[0], idx[-1], int(len(np.unique(day_codes))))
