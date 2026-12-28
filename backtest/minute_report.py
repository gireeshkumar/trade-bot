"""Everything reported about the minute-level replay of the Expiry-Eve Trend Spread.

    python -m backtest.minute_report      # needs data from backtest.options_data and backtest.dhan_options

Writes docs/minute_selling_results.md, and per-trade CSVs in data/dhan/ (they hold Dhan's prices, so not in git).
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from . import minute_selling as ms
from .data import RAW_DIR, load_1min
from .dhan_options import DHAN_DIR, find_expiries, load_chain, sessions
from .minute_selling import Exit, run_all
from .option_selling import EVE, daily_signals, simulate, stats, Market
from .options_data import INDEX, OPTIONS

DOCS = Path(__file__).resolve().parent.parent / "docs"
TUESDAY = pd.Timestamp("2025-09-01")     # Nifty expiry moved to Tuesday, Sensex to Thursday
ERAS = [("2022-24", "2021-12-01", "2024-12-31"), ("2025-26", "2025-01-01", "2026-12-31")]

STOPS = {
    "Hold to settlement (current rule)": Exit(),
    "Stop: spread costs 2x credit": Exit(spread_x=2),
    "Stop: spread costs 3x credit": Exit(spread_x=3),
    "Stop: spread costs 4x credit": Exit(spread_x=4),
    "Stop: spread costs 5x credit": Exit(spread_x=5),
    "Stop: spread costs 6x credit": Exit(spread_x=6),
    "Stop: spread costs 8x credit": Exit(spread_x=8),
    "Stop: sold option at 2x its price": Exit(short_x=2),
    "Stop: sold option at 3x its price": Exit(short_x=3),
    "Stop: index half-way to the strike": Exit(touch=0.5),
    "Stop: index touches the strike": Exit(touch=0.0),
    "Stop: index 0.5 straddle past the strike": Exit(touch=-0.5),
    "Stop: index 0.75 straddle past the strike": Exit(touch=-0.75),
    "Stop: 3x credit, expiry day from 09:30": Exit(spread_x=3, stop_from="09:30"),
    "Take profit at 80% of credit": Exit(target=0.8),
    "Close at 09:20 on expiry day": Exit(at="09:20"),
    "Close at 12:00 on expiry day": Exit(at="12:00"),
    "Close at 15:00 on expiry day": Exit(at="15:00"),
}


def md(df: pd.DataFrame) -> str:
    df = df.reset_index() if df.index.name else df
    rows = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    return "\n".join(rows + ["| " + " | ".join("" if pd.isna(v) else f"{v:,.0f}" if isinstance(v, (float, np.floating)) and abs(v) >= 100
                                               else str(v) for v in r) + " |" for r in df.itertuples(index=False)])


def summary(t: pd.DataFrame) -> dict:
    s = stats(t)
    keep = ["trades", "win_pct", "pf", "avg_net", "net_per_year", "max_dd", "worst", "t_stat"]
    return {k: s.get(k) for k in keep}


def by_era(t: pd.DataFrame) -> dict:
    return {f"pf {n}": stats(t[t.entry_date.between(a, b)]).get("pf") for n, a, b in ERAS}


def boot(n: np.ndarray, reps: int = 20000) -> tuple[float, float, float]:
    """90% range of the average trade, and the share of resamples where it is a loss."""
    r = np.random.default_rng(1).choice(n, (reps, len(n))).mean(axis=1)
    return float(np.quantile(r, .05)), float(np.quantile(r, .95)), float((r <= 0).mean())


class Data:
    def __init__(self):
        opt, idx = pd.read_parquet(OPTIONS), pd.read_parquet(INDEX)
        days = pd.DatetimeIndex(sorted(opt["date"].unique()))
        self.sig = daily_signals(load_1min(RAW_DIR), days)
        self.market = Market(opt, idx, self.sig)
        self.opt = opt
        self.close = {n: pd.read_parquet(DHAN_DIR / n / "daily.parquet")["close"] for n in ("NIFTY", "SENSEX")}
        self.ref = {n: float(c.iloc[-1]) for n, c in self.close.items()}
        self.sessions = sessions()
        self.expiries = {n: [e for e in find_expiries(n) if e in self.close[n].index] for n in ("NIFTY", "SENSEX")}

    def far_nifty(self, eve, expiry):
        def f(typ, target):
            q = self.market.liquid.get((eve, expiry), {}).get(typ, {})
            k = ms.nearest(q, target, 50, 110)
            return None if k is None else (k, q[k])
        return f

    def trades(self, index: str, flip: bool = False, capped: bool = False, **kw):
        out, skipped = [], []
        pos = {d: i for i, d in enumerate(self.sessions)}
        for e in self.expiries[index]:
            if pos.get(e, 0) == 0:
                continue
            eve = self.sessions[pos[e] - 1]
            side = self.sig["ut75"].get(eve, np.nan) * (-1 if flip else 1)
            if not side or np.isnan(side):
                continue
            far = self.far_nifty(eve, e) if index == "NIFTY" and not capped else None
            t = ms.build_trade(index, eve, e, side, float(self.close[index][e]), self.ref[index], far_quote=far, **kw)
            (skipped if isinstance(t, str) else out).append((e, t) if isinstance(t, str) else t)
        return out, skipped


def check_prices(d: Data, trades) -> pd.DataFrame:
    """NSE's close is the volume-weighted average of the last half hour. Rebuild it from Dhan's minutes."""
    rows = []
    o = d.opt.set_index(["date", "expiry", "type", "strike"])["close"].sort_index()
    for t in trades:
        ch = load_chain("NIFTY", t.eve, t.expiry)
        late = "15:10" if t.eve >= pd.Timestamp("2026-08-03") else "15:00"
        ch = ch[(ch.time >= t.eve + pd.Timedelta(late + ":00")) & (ch.time < t.eve + pd.Timedelta("16:00:00")) & (ch.volume > 0)]
        for leg, k in (("short", t.short), ("long", t.long)):
            x = ch[(ch.type == t.typ) & (ch.strike == k)]
            if len(x) < 25:
                continue
            tp = (x.high + x.low + x.close) / 3
            nse = o.get((t.eve, t.expiry, t.typ, k))
            if nse is not None:
                rows.append({"eve": t.eve, "leg": leg, "dhan": (tp * x.volume).sum() / x.volume.sum(), "nse": float(nse)})
    return pd.DataFrame(rows)


def paired_t(x: pd.Series) -> float:
    return round(x.mean() / x.std() * len(x) ** .5, 1) if x.std() > 0 else np.nan


def stop_table(trades) -> pd.DataFrame:
    """"gain" is the average rupees a rule adds per trade over holding; "gain t" its paired t-statistic."""
    rows = []
    hold = run_all(trades).net
    for name, x in STOPS.items():
        t = run_all(trades, x)
        rows.append({"rule": name, **summary(t), **by_era(t), "left early %": round(100 * (t.reason != "settled").mean()),
                     "gain": round((t.net - hold).mean()), "gain t": paired_t(t.net - hold)})
    return pd.DataFrame(rows)


def years(t: pd.DataFrame) -> pd.DataFrame:
    g = t.groupby(t.entry_date.dt.year)
    return pd.DataFrame({"trades": g.size(), "win %": (g.net.apply(lambda n: 100 * (n > 0).mean())).round(1), "net": g.net.sum().round(),
                         "avg": g.net.mean().round(), "worst": g.net.min().round(),
                         "pf": g.net.apply(lambda n: round(n[n > 0].sum() / max(-n[n < 0].sum(), 1), 2))}).rename_axis("year")


def main() -> None:
    d = Data()
    nifty, sk_n = d.trades("NIFTY")
    sensex, sk_s = d.trades("SENSEX")
    with open(DHAN_DIR / "trades.pkl", "wb") as f:
        pickle.dump((nifty, sensex), f)
    out = ["# Expiry-eve trend spread on minute-by-minute option prices", "",
           f"Generated by `python -m backtest.minute_report`. Nifty {nifty[0].eve:%d %b %Y} to {nifty[-1].expiry:%d %b %Y}; "
           + (f"Sensex {sensex[0].eve:%d %b %Y} to {sensex[-1].expiry:%d %b %Y}." if sensex else "Sensex: not downloaded yet."),
           "Rupees are per lot (Nifty 65, Sensex 20), after charges and slippage, at today's index level.",
           "Strikes are picked from 15:00 quotes and filled at the 15:01 candle's close. A stop triggers on a candle's",
           "close and fills at the next candle's close, with double slippage.", ""]
    add = out.append

    add("## 1. Is the data right?\n")
    first = d.sessions[1]
    official = [e for e in d.market.all_expiries if e >= first]
    found = set(d.expiries["NIFTY"])
    add(f"- Nifty expiry days: {len(official)} in NSE's files, {len(found & set(official))} also found in Dhan's, "
        f"missing {[f'{e:%Y-%m-%d}' for e in official if e not in found]}, extra {[f'{e:%Y-%m-%d}' for e in sorted(found - set(official))]}.")
    c = check_prices(d, nifty)
    for leg, g in c.groupby("leg"):
        e = (g.dhan - g.nse).abs()
        add(f"- {leg} leg, Dhan's last half hour against NSE's official close: {len(g)} checked, median gap {e.median():.2f} points, "
            f"95% within {e.quantile(.95):.2f}, largest {e.max():.2f}.")
    for n, tr, sk in (("Nifty", nifty, sk_n), ("Sensex", sensex, sk_s)):
        if not tr:
            continue
        h = pd.Series([t.hedge for t in tr]).value_counts().to_dict()
        add(f"- {n}: {len(tr)} trades; hedge price from {h}; skipped {[(f'{e:%Y-%m-%d}', r) for e, r in sk if r != 'no data']}, "
            f"not downloaded {sum(r == 'no data' for _, r in sk)}.")
        near = pd.concat([t.path.assign(gap=(t.path.spot - t.short) * (-1 if t.typ == 'CE' else 1) / t.straddle) for t in tr])
        near = near[near.gap < 0.5]
        add(f"  When the index was within half a straddle of the sold strike or past it, the sold option had a real price in "
            f"{100 * near.s_seen.mean():.1f}% of minutes and the hedge in {100 * near.l_seen.mean():.1f}%.")
    add("")

    base_n, base_s = run_all(nifty), run_all(sensex)
    base_n.to_csv(DHAN_DIR / "minute_nifty_trades.csv", index=False, float_format="%.2f")
    have = [x for x in (("Nifty", nifty, base_n), ("Sensex", sensex, base_s)) if x[1]]
    if sensex:
        base_s.to_csv(DHAN_DIR / "minute_sensex_trades.csv", index=False, float_format="%.2f")
    old = simulate(d.market, EVE, start=nifty[0].eve)
    old = old[old.entry_date.isin(base_n.entry_date)]
    m = old.merge(base_n, on="entry_date", suffixes=("_old", ""))
    same = m[m.legs == ["-%g%s +%g%s" % (s, t, l, t) for s, l, t in zip(m.short, m.long, m.type)]]
    add("## 2. Daily prices against real 3 PM prices, same Nifty weeks\n")
    add(md(pd.DataFrame([{"prices": "NSE daily close (old backtest)", **summary(old), **by_era(old)},
                         {"prices": "Dhan 15:01 (this one)", **summary(base_n), **by_era(base_n)}])))
    add(f"\nSame strikes in {len(same)} of {len(m)} weeks. Average credit {m.credit_old.mean():.1f} old, {m.credit.mean():.1f} new.\n")

    add("## 3. By year, held to settlement\n")
    for n, _, t in have:
        add(f"### {n}\n\n{md(years(t))}\n")
    rows = []
    for n, _, t in have:
        for lab, x in (("all", t), ("2022-24", t[t.entry_date < "2025"]), ("2025-26", t[t.entry_date >= "2025"]),
                       ("since Sep 2025", t[t.entry_date >= TUESDAY]), ("2026", t[t.entry_date >= "2026"])):
            lo, hi, p = boot(x.net.to_numpy())
            rows.append({"index": n, "period": lab, **summary(x), "avg: low": round(lo), "avg: high": round(hi), "chance no edge %": round(100 * p)})
    add("Range of the true average per trade (90%, resampled) and how often a resample loses money:\n")
    add(md(pd.DataFrame(rows)) + "\n")

    add("## 4. Stops and early exits\n")
    for n, tr, _ in have:
        add(f"### {n}\n\n{md(stop_table(tr))}\n")

    add("## 5. Does the trend side matter?\n")
    rows = []
    for n, _, t in have:
        anti = run_all(d.trades(n.upper(), flip=True)[0])
        rows += [{"index": n, "side": "with the trend", **summary(t), **by_era(t)}, {"index": n, "side": "against", **summary(anti), **by_era(anti)}]
    add(md(pd.DataFrame(rows)) + "\n")

    add("## 6. Sensitivity\n")
    rows = []
    for n, tr, _ in have:
        n, c0 = n.upper(), ms.SENSEX_COSTS if n == "Sensex" else ms.NIFTY_COSTS
        for k in (0, 2, 3, 5):
            t = run_all(tr, c=ms.double_slip(c0, k))
            rows.append({"index": n, "change": f"slippage x{k}", **summary(t), **by_era(t)})
        for a, b in (("14:29", "14:31"), ("15:09", "15:11"), ("15:19", "15:21")):
            t = run_all(d.trades(n, decide=a, fill=b)[0])
            rows.append({"index": n, "change": f"enter at {b}", **summary(t), **by_era(t)})
        for k, w in ((1.0, 1.0), (1.0, 1.5), (0.75, 2.0), (1.25, 1.5)):
            t = run_all(d.trades(n, k=k, wing=w)[0])
            rows.append({"index": n, "change": f"sell {k} out, hedge {w} further", **summary(t), **by_era(t)})
    t = run_all(d.trades("NIFTY", capped=True)[0])
    rows.append({"index": "NIFTY", "change": "hedge capped at Dhan's 10 strikes", **summary(t), **by_era(t)})
    add(md(pd.DataFrame(rows)) + "\n")

    if sensex:
        add("## 7. Nifty and Sensex together, one lot each\n")
        since = base_s.entry_date.min()
        a, b = base_n[base_n.entry_date >= since], base_s
        both = pd.concat([a, b]).sort_values("exit_date")
        add(md(pd.DataFrame([{"what": w, **summary(t), **by_era(t)} for w, t in (("Nifty, same period", a), ("Sensex", b), ("Both", both))])))
        mth = pd.DataFrame({k: t.groupby(t.exit_date.dt.to_period("M")).net.sum() for k, t in (("n", a), ("s", b), ("both", both))}).fillna(0)
        add(f"\nMonthly correlation {mth.n.corr(mth.s):.2f}. Losing months: Nifty {100 * (mth.n < 0).mean():.0f}%, Sensex {100 * (mth.s < 0).mean():.0f}%, "
            f"both {100 * (mth.both < 0).mean():.0f}%. Worst month for both {mth.both.min():,.0f}.\n")

    add("## 8. Ten worst trades\n")
    w = pd.concat([t for *_, t in have]).nsmallest(10, "net")
    add(md(w[["index", "exit_date", "type", "short", "long", "credit", "debit", "net", "worst_minute"]].assign(exit_date=w.exit_date.dt.strftime("%Y-%m-%d")).round(1)))
    (DOCS / "minute_selling_results.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
