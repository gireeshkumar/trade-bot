"""UT Bot on its own: long on UT Buy, short on UT Sell, flat by 15:15 IST.

No ORB, no VWAP, no ATR stop or target. Stop-and-reverse: a Buy closes any
short and goes long; a Sell closes any long and goes short. Signals are read
on bar close and filled at the next bar's open plus slippage. New entries are
allowed for signal bars starting from 09:15 up to (not including) 15:00;
everything is closed at the open of the 15:15 bar.

    python -m backtest.ut_only        # writes docs/ut_bot_results.md
"""
from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from datetime import time
from pathlib import Path

import numpy as np
import pandas as pd

from tradebot import indicators as ind
from .costs import CostModel, DHAN_FUT_2026, DHAN_FUT_OLD_STT, NO_COSTS
from .data import load_5min
from .engine import Result
from .metrics import summarize, by_year, _pf
from .run import IS_START, IS_END, OOS_START, OOS_END, table, df_md

OUT = Path(__file__).resolve().parent.parent / "docs"
KEYS = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
PERIODS = [5, 10, 14, 20, 30]
TIMEFRAMES = ["5min", "15min"]
MIN_IS_TRADES = 150


@dataclass(frozen=True)
class UTParams:
    key: float = 1.0
    atr_period: int = 10
    entry_end: time = time(15, 0)
    exit_time: time = time(15, 15)
    qty: int = 65


def resample(df5: pd.DataFrame, rule: str) -> pd.DataFrame:
    if rule == "5min":
        return df5
    rs = df5.resample(rule, origin="start_day", offset="15min", label="left", closed="left")
    out = rs.agg({"open": "first", "high": "max", "low": "min", "close": "last"})
    out["volume"] = rs["volume"].sum(min_count=1)
    return out.dropna(subset=["open"])


def ut_signals(df: pd.DataFrame, p: UTParams) -> pd.DataFrame:
    s = df.copy()
    s["ut_stop"] = ind.ut_bot_stop(s["close"], ind.atr(s, p.atr_period), p.key)
    c, st = s["close"], s["ut_stop"]
    s["ut_buy"] = (c > st) & (c.shift(1) <= st.shift(1))
    s["ut_sell"] = (c < st) & (c.shift(1) >= st.shift(1))
    s.iloc[: p.atr_period, s.columns.get_indexer(["ut_buy", "ut_sell"])] = False  # warm-up
    return s


def run_ut(sig: pd.DataFrame, p: UTParams, costs: CostModel = DHAN_FUT_2026,
           start=None, end=None) -> Result:
    tz = sig.index.tz
    if start is not None:
        sig = sig[sig.index >= pd.Timestamp(start, tz=tz)]
    if end is not None:
        sig = sig[sig.index < pd.Timestamp(end, tz=tz) + pd.Timedelta(days=1)]
    idx = sig.index
    o, c = sig["open"].to_numpy(float), sig["close"].to_numpy(float)
    buy, sell = sig["ut_buy"].to_numpy(bool), sig["ut_sell"].to_numpy(bool)
    day = pd.factorize(idx.normalize())[0]
    tod = idx.time
    slip, qty = costs.slippage_pts, p.qty
    trades = []
    pos, entry_px, entry_t = 0, 0.0, None
    pending = 0

    def close(i, px, reason):
        nonlocal pos
        pts = (px - entry_px) * pos
        cost = costs.round_trip(entry_px, px, qty, long=pos > 0)
        trades.append((entry_t, idx[i], "long" if pos > 0 else "short", entry_px, px, 0.0,
                       reason, pts, pts * qty, cost, pts * qty - cost))
        pos = 0

    for i in range(len(idx)):
        if i > 0 and day[i] != day[i - 1]:
            if pos:
                close(i - 1, c[i - 1], "eod")
            pending = 0
        if pending and tod[i] < p.exit_time:
            if pos == -pending:
                close(i, o[i] - slip * pos, "reverse")
            if pos == 0:
                pos, entry_px, entry_t = pending, o[i] + slip * pending, idx[i]
        pending = 0
        if pos and tod[i] >= p.exit_time:
            close(i, o[i] - slip * pos, "eod")
            continue
        if tod[i] < p.entry_end and i + 1 < len(idx) and day[i + 1] == day[i]:
            if buy[i] and pos <= 0:
                pending = 1
            elif sell[i] and pos >= 0:
                pending = -1
    cols = ["entry_time", "exit_time", "side", "entry", "exit", "sl_dist", "reason",
            "points", "gross", "costs", "net"]
    return Result(pd.DataFrame(trades, columns=cols), None, costs, idx[0], idx[-1],
                  int(len(np.unique(day))))


def main():
    df5 = load_5min()
    bars = {tf: resample(df5, tf) for tf in TIMEFRAMES}
    rows = []
    sigs = {}
    for tf, k, n in itertools.product(TIMEFRAMES, KEYS, PERIODS):
        p = UTParams(key=k, atr_period=n)
        sig = ut_signals(bars[tf], p)
        sigs[(tf, k, n)] = sig
        s = summarize(run_ut(sig, p, start=IS_START, end=IS_END))
        s0 = summarize(run_ut(sig, p, NO_COSTS, start=IS_START, end=IS_END))
        rows.append({"tf": tf, "key": k, "atr_period": n, "trades": s["trades"],
                     "trades_per_day": round(s["trades"] / max(1, s["years"] * 248), 2),
                     "pf": s["profit_factor"], "pf_zero_cost": s0["profit_factor"],
                     "win_rate": s["win_rate_pct"], "net_pnl": s["net_pnl"]})
    sw = pd.DataFrame(rows)
    (OUT / "results").mkdir(parents=True, exist_ok=True)
    sw.to_csv(OUT / "results" / "ut_is_sweep.csv", index=False)

    results, best = {}, {}
    defaults = {}
    for tf in TIMEFRAMES:
        # TradingView UT Bot defaults: key 1, ATR 10
        p = UTParams()
        defaults[tf] = p
        for name, kw in [(f"{tf} key 1 ATR 10, in-sample 2017-22", dict(start=IS_START, end=IS_END)),
                         (f"{tf} key 1 ATR 10, out-of-sample 2023-26", dict(start=OOS_START, end=OOS_END))]:
            results[name] = summarize(run_ut(sigs[(tf, 1.0, 10)], p, **kw))
        e = sw[(sw.tf == tf) & (sw.trades >= MIN_IS_TRADES)].sort_values("pf", ascending=False).iloc[0]
        pb = UTParams(key=float(e.key), atr_period=int(e.atr_period))
        best[tf] = pb
        sig = sigs[(tf, pb.key, pb.atr_period)]
        for name, kw in [(f"{tf} IS-best key {pb.key} ATR {pb.atr_period}, in-sample", dict(start=IS_START, end=IS_END)),
                         (f"{tf} IS-best key {pb.key} ATR {pb.atr_period}, out-of-sample", dict(start=OOS_START, end=OOS_END))]:
            results[name] = summarize(run_ut(sig, pb, **kw))

    # cost sensitivity for each timeframe's IS-best, out-of-sample
    cost_rows = {}
    for tf, pb in best.items():
        sig = sigs[(tf, pb.key, pb.atr_period)]
        for cname, cm in [("no costs", NO_COSTS), ("old STT 0.02%", DHAN_FUT_OLD_STT),
                          ("current costs", DHAN_FUT_2026)]:
            cost_rows[f"{tf} IS-best, {cname}"] = summarize(run_ut(sig, pb, cm, start=OOS_START, end=OOS_END))

    # stability: OOS PF of every combination with zero cost and with costs
    oos_rows = []
    for (tf, k, n), sig in sigs.items():
        p = UTParams(key=k, atr_period=n)
        a = run_ut(sig, p, NO_COSTS, start=OOS_START, end=OOS_END).trades
        b = run_ut(sig, p, start=OOS_START, end=OOS_END).trades
        oos_rows.append({"tf": tf, "key": k, "atr_period": n, "oos_pf_zero_cost": round(_pf(a.net), 2),
                         "oos_pf": round(_pf(b.net), 2)})
    oos = pd.DataFrame(oos_rows)
    oos.to_csv(OUT / "results" / "ut_oos_grid.csv", index=False)

    best_oos = max(results[k]["profit_factor"] for k in results if "IS-best" in k and "out-of-sample" in k)
    verdict = "GO" if best_oos > 1.3 else "NO-GO"
    tf_best = max(best, key=lambda tf: results[f"{tf} IS-best key {best[tf].key} ATR {best[tf].atr_period}, out-of-sample"]["profit_factor"])
    pb = best[tf_best]
    yr = by_year(run_ut(sigs[(tf_best, pb.key, pb.atr_period)], pb))
    json.dump({"results": results, "costs": cost_rows, "verdict": verdict,
               "best": {tf: vars(p) for tf, p in best.items()}},
              open(OUT / "results" / "ut_summary.json", "w"), indent=1, default=str)

    def top(tf):
        return df_md(sw[sw.tf == tf].sort_values("pf", ascending=False).head(8), index=False)

    md = f"""# Backtest results: UT Bot on its own

Generated by `python -m backtest.ut_only`. Long on UT Buy, short on UT Sell
(stop-and-reverse), no ORB/VWAP/ATR stop/target, entries until 15:00, flat by
15:15 IST. Nifty 50 spot index, Dhan futures costs at current rates, 1 lot = 65,
1 pt slippage per fill. Tuned on {IS_START} to {IS_END}, tested on {OOS_START} to {OOS_END}.

Verdict against net profit factor > 1.3 after costs: **{verdict}**.

## Headline

{table(results)}

## Cost sensitivity (IS-best per timeframe, out-of-sample)

{table(cost_rows)}

## In-sample sweep (key {KEYS} x ATR period {PERIODS}), top 8 by net PF

5-minute:

{top("5min")}

15-minute:

{top("15min")}

Combinations with in-sample net PF > 1: {(sw.pf > 1).sum()} of {len(sw)}.
Combinations with in-sample PF > 1 even at zero cost: {(sw.pf_zero_cost > 1).sum()} of {len(sw)}.
Out-of-sample, combinations with net PF > 1: {(oos.oos_pf > 1).sum()} of {len(oos)}; at zero cost: {(oos.oos_pf_zero_cost > 1).sum()} of {len(oos)}.

## By year ({tf_best}, key {pb.key}, ATR {pb.atr_period}, current costs)

{df_md(yr)}
"""
    (OUT / "ut_bot_results.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
