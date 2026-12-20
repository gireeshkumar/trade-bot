"""Run the full study and write docs/backtest_results.md.

    python -m backtest.run            # uses cached data/nifty_5min.csv.gz
    python -m backtest.run --refresh  # re-download the source data first
"""
from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import replace
from pathlib import Path

import pandas as pd

from tradebot.strategy import StrategyParams, compute_signals
from .costs import DHAN_FUT_2026, DHAN_FUT_OLD_STT, NO_COSTS
from .data import load_5min
from .engine import run_backtest
from .metrics import summarize, by_year, _pf
from .options_estimate import reprice

IS_START, IS_END = "2017-04-01", "2022-12-31"
OOS_START, OOS_END = "2023-01-01", "2026-12-31"
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs"

GRID = {
    "ut_key": [1.0, 2.0, 3.0],
    "require_fresh_ut": [False, True],
    "max_or_pct": [0.4, 0.6, 1.0],
    "sl_mult": [1.0, 1.5, 2.0],
    "rr": [1.0, 1.5, 2.0, 3.0],
    "trade_end": ["11:00", "14:30"],
}
MIN_IS_TRADES = 150


def sweep(df: pd.DataFrame, base: StrategyParams):
    rows = []
    sig_keys = ["ut_key", "require_fresh_ut", "max_or_pct", "trade_end"]
    for sv in itertools.product(*(GRID[k] for k in sig_keys)):
        p_sig = replace(base, **dict(zip(sig_keys, sv)))
        sig = compute_signals(df, p_sig)
        for sl, rr in itertools.product(GRID["sl_mult"], GRID["rr"]):
            p = replace(p_sig, sl_mult=sl, rr=rr)
            r = run_backtest(df, p, DHAN_FUT_2026, signals=sig, start=IS_START, end=IS_END)
            s = summarize(r)
            rows.append({**dict(zip(sig_keys, sv)), "sl_mult": sl, "rr": rr,
                         "trades": s["trades"], "pf": s.get("profit_factor", 0),
                         "pf_gross": s.get("profit_factor_gross", 0),
                         "net_pnl": s.get("net_pnl", 0), "win_rate": s.get("win_rate_pct", 0)})
    return pd.DataFrame(rows)


def df_md(d: pd.DataFrame, index: bool = True) -> str:
    d = d.reset_index() if index else d
    head = "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns)
    rows = ["| " + " | ".join(str(v) for v in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join([head] + rows)


def fmt_summary(s: dict) -> str:
    keys = ["period", "trades", "trades_per_year", "win_rate_pct", "profit_factor",
            "profit_factor_gross", "net_pnl", "gross_pnl", "total_costs", "avg_trade_net",
            "avg_trade_pts_gross", "avg_cost_per_trade", "max_drawdown",
            "max_drawdown_pct_capital", "return_pct_capital_per_year", "sharpe_daily",
            "long_pf", "short_pf", "exit_reasons"]
    return "\n".join(f"| {k} | {s.get(k)} |" for k in keys)


def table(results: dict[str, dict]) -> str:
    cols = ["trades", "win_rate_pct", "profit_factor", "profit_factor_gross", "net_pnl",
            "avg_trade_net", "max_drawdown", "sharpe_daily"]
    head = "| run | " + " | ".join(cols) + " |\n|" + "---|" * (len(cols) + 1)
    lines = [head]
    for name, s in results.items():
        lines.append(f"| {name} | " + " | ".join(str(s.get(c)) for c in cols) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--no-sweep", action="store_true")
    args = ap.parse_args()

    df = load_5min(refresh=args.refresh)
    base = StrategyParams()
    res = {}

    sig = compute_signals(df, base)
    runs = {
        "Pine defaults, in-sample 2017-22": dict(start=IS_START, end=IS_END),
        "Pine defaults, out-of-sample 2023-26": dict(start=OOS_START, end=OOS_END),
        "Pine defaults, full 2017-26": dict(),
    }
    results = {}
    for name, kw in runs.items():
        r = run_backtest(df, base, DHAN_FUT_2026, signals=sig, **kw)
        res[name] = r
        results[name] = summarize(r)

    # cost sensitivity on OOS
    cost_rows = {}
    for cname, cm in [("no costs, no slippage", NO_COSTS),
                      ("old STT 0.02%, 1pt slippage", DHAN_FUT_OLD_STT),
                      ("current STT 0.05%, 1pt slippage", DHAN_FUT_2026),
                      ("current STT, 2pt slippage", replace(DHAN_FUT_2026, slippage_pts=2.0))]:
        cost_rows[cname] = summarize(run_backtest(df, base, cm, signals=sig, start=OOS_START, end=OOS_END))

    # VWAP proxy check on 2026 (only year with volume)
    df_novol = df.copy()
    df_novol["volume"] = float("nan")
    vw_rows = {}
    for vname, d in [("2026, real index-volume VWAP", df), ("2026, equal-weight VWAP proxy", df_novol)]:
        for cname, cm in [("no costs", NO_COSTS), ("Dhan costs", DHAN_FUT_2026)]:
            vw_rows[f"{vname}, {cname}"] = summarize(run_backtest(d, base, cm, start="2026-01-01", end=OOS_END))
    s_vol = compute_signals(df.loc["2026"], base)
    s_nov = compute_signals(df_novol.loc["2026"], base)
    agree = ((s_vol.close > s_vol.vwap) == (s_nov.close > s_nov.vwap)).mean()

    # parameter sweep on in-sample only
    (OUT / "results").mkdir(parents=True, exist_ok=True)
    sweep_md = "Sweep skipped."
    best_rows = {}
    if not args.no_sweep:
        sw = sweep(df, base)
        sw.to_csv(OUT / "results" / "is_sweep.csv", index=False)
        elig = sw[sw.trades >= MIN_IS_TRADES].sort_values("pf", ascending=False)
        top = elig.head(10)
        sweep_md = (f"{len(sw)} combinations on {IS_START} to {IS_END}, Dhan costs, "
                    f"ranked by net profit factor (min {MIN_IS_TRADES} trades). "
                    f"{(elig.pf > 1).sum()} of {len(elig)} eligible combinations had net PF > 1; "
                    f"{(elig.pf > 1.3).sum()} had PF > 1.3. Best gross PF (before costs): "
                    f"{sw.pf_gross.max():.2f}.\n\nTop 10:\n\n" + df_md(top, index=False))
        b = top.iloc[0].to_dict()
        pbest = replace(base, ut_key=b["ut_key"], require_fresh_ut=bool(b["require_fresh_ut"]),
                        max_or_pct=b["max_or_pct"], trade_end=b["trade_end"],
                        sl_mult=b["sl_mult"], rr=b["rr"])
        for name, kw in [("IS-best, in-sample 2017-22", dict(start=IS_START, end=IS_END)),
                         ("IS-best, out-of-sample 2023-26", dict(start=OOS_START, end=OOS_END))]:
            r = run_backtest(df, pbest, DHAN_FUT_2026, **kw)
            res[name] = r
            best_rows[name] = summarize(r)
        best_params = {k: pbest.to_dict()[k] for k in GRID}
    results.update(best_rows)

    # options rough estimate on OOS defaults trades
    oos = res["Pine defaults, out-of-sample 2023-26"]
    rp = reprice(oos.trades, base.qty, DHAN_FUT_2026.slippage_pts)
    opt = {"trades": len(rp), "pf_net": round(_pf(rp.opt_net), 2), "pf_gross": round(_pf(rp.opt_gross), 2),
           "net_pnl": round(rp.opt_net.sum()), "avg_charges": round(rp.opt_costs.mean()),
           "fut_avg_charges": round(oos.trades.costs.mean())}

    oos_s = results["Pine defaults, out-of-sample 2023-26"]
    best_oos = best_rows.get("IS-best, out-of-sample 2023-26", {})
    go = oos_s["profit_factor"] > 1.3 and best_oos.get("profit_factor", 0) > 1.3
    verdict = "GO" if go else "NO-GO"

    (OUT / "results").mkdir(parents=True, exist_ok=True)
    oos.trades.to_csv(OUT / "results" / "trades_defaults_oos.csv", index=False)
    by_year(res["Pine defaults, full 2017-26"]).to_csv(OUT / "results" / "by_year_defaults.csv")
    json.dump({"results": results, "costs": cost_rows, "vwap": vw_rows, "options_rough": opt,
               "best_params": best_params if best_rows else None, "verdict": verdict},
              open(OUT / "results" / "summary.json", "w"), indent=1, default=str)

    md = f"""# Backtest results: Nifty ORB + VWAP + UT Bot

Generated by `python -m backtest.run`. Verdict against net profit factor > 1.3 after costs: **{verdict}**.

## Headline (Dhan futures costs at current rates, 1 lot = 65, 1 pt slippage per market fill)

{table(results)}

Out-of-sample, Pine defaults:

| metric | value |
|---|---|
{fmt_summary(oos_s)}

{"IS-best parameters: `" + json.dumps(best_params) + "`" if best_rows else ""}

## By year (Pine defaults, Dhan costs)

{df_md(by_year(res["Pine defaults, full 2017-26"]))}

## Cost sensitivity (Pine defaults, out-of-sample 2023-26)

{table(cost_rows)}

## VWAP proxy check (2026, the only year with volume in the data)

Bars where close-vs-VWAP side agrees between real-volume VWAP and the equal-weight proxy: {agree:.1%}.

{table(vw_rows)}

## In-sample parameter sweep

{sweep_md}

## Options, rough estimate (out-of-sample trades re-priced as ATM weekly buys)

Assumptions: delta 0.5, theta 35 premium pts/day, premium 150, 0.75 pt slippage per side, current option charges. Not a real options backtest.

| trades | PF net | PF gross | net P&L | avg charges/trade (options) | avg charges/trade (futures) |
|---|---|---|---|---|---|
| {opt['trades']} | {opt['pf_net']} | {opt['pf_gross']} | {opt['net_pnl']} | {opt['avg_charges']} | {opt['fut_avg_charges']} |
"""
    (OUT / "backtest_results.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
