"""One run of the four finalists on the unseen years, with random entries and real option prices."""
from __future__ import annotations

import json
import math
from statistics import NormalDist

import numpy as np
import pandas as pd

from .options_estimate import OptionAssumptions
from .range_trading import LOT, OPT_DIR, OUT, bars, features, net_points, randomise, run, stats

N = NormalDist().cdf
A = OptionAssumptions()


def charges(buy: float, sell: float) -> float:
    """Rupees for one lot bought and sold: Dhan option charges on the actual premiums."""
    b, s = buy * LOT, sell * LOT
    base = 2 * A.brokerage_per_order + (b + s) * (A.exch_txn_pct + A.sebi_pct) / 100
    return base * (1 + A.gst_pct / 100) + s * A.stt_sell_pct / 100 + b * A.stamp_buy_pct / 100


def black(f, k, sd, call):
    if sd <= 0:
        return max(f - k, 0) if call else max(k - f, 0)
    d1 = math.log(f / k) / sd + sd / 2
    c = f * N(d1) - k * N(d1 - sd)
    return c if call else c - f + k


def reprice(q, k, call):
    """Price of strike k from the at-the-money call and put of the same minute (parity forward, straddle volatility)."""
    k0, c, p = q
    f = k0 + c - p
    lo, hi = 1e-6, 0.5
    for _ in range(40):
        s = (lo + hi) / 2
        lo, hi = (s, hi) if black(f, k0, s, True) + black(f, k0, s, False) < c + p else (lo, s)
    return max(black(f, k, lo, call), 0.05)


def quotes():
    d = pd.concat([pd.read_parquet(f) for f in sorted((OPT_DIR / "atm").glob("*.parquet"))], ignore_index=True)
    w = d.pivot_table(index=["time", "strike"], columns="type", values=["open", "close"]).dropna().reset_index("strike")
    w = w[~w.index.duplicated()]
    f = {k: dict(zip(w.index, zip(w.strike, w[(k, "CE")], w[(k, "PE")]))) for k in ("open", "close")}
    last = w[w.index.hour * 60 + w.index.minute <= 15 * 60 + 28].groupby(lambda t: t.normalize()).tail(1)
    tv = np.minimum(last[("close", "CE")], last[("close", "PE")]) / last.strike
    return f, {t.normalize() for t in tv.index[tv < 0.001]}


def options(t, q, expiries):
    """Buy the at-the-money weekly call or put at entry, sell it when the index trade ends."""
    rows = []
    for r in t.itertuples():
        t0 = r.date + pd.Timedelta(minutes=555 + r.m_in)
        t1 = r.date + pd.Timedelta(minutes=555 + r.m_out)
        a, z = q["open" if r.market else "close"].get(t0), q["open" if r.why == 2 else "close"].get(t1)
        if a is None or z is None:
            continue
        call = r.side > 0
        buy = a[1] if call else a[2]
        same = a[0] == z[0]
        sell = (z[1] if call else z[2]) if same else reprice(z, a[0], call)
        b, s = buy + A.slippage_pts, max(sell - A.slippage_pts, 0.05)
        rows.append((r.date, r.gross, buy, sell, (sell - buy) * LOT, (s - b) * LOT - charges(b, s), same, r.date in expiries))
    return pd.DataFrame(rows, columns=["date", "gross", "buy", "sell", "raw", "net", "same", "expiry"])


def check_reprice(q):
    """Repriced option against its real minute price, where the full chain exists."""
    err = []
    for f in sorted((OPT_DIR / "chain").glob("*.parquet"))[::10]:
        d = pd.read_parquet(f)
        if not len(d):
            continue
        d = d[(d.time.dt.minute == 30) & (d.time.dt.hour < 15)]
        for r in d.itertuples():
            z = q["close"].get(r.time)
            if z and 0 < abs(r.strike - z[0]) <= 100:
                err.append((r.close, reprice(z, r.strike, r.type == "CE") - r.close))
    e = pd.DataFrame(err, columns=["price", "err"])
    return {"checked": len(e), "median_error": round(e.err.median(), 2), "median_abs": round(e.err.abs().median(), 2),
            "p95_abs": round(e.err.abs().quantile(.95), 2)}


def final():
    x = features(bars())
    today = x["b"][-1, -1, 3]
    cut, end = int(x["days"].searchsorted(pd.Timestamp("2023-01-01"))), len(x["days"])
    q, expiries = quotes()
    res = {"reprice_check": check_reprice(q), "today": today}
    print(res)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    main, caps, order, years = [], [], [], []
    for name, c in json.loads((OUT / "range_finalists.json").read_text()).items():
        t = run(x, c, cut, end, today)
        o = options(t, q, expiries)
        raw = t[["day", "m_in", "m_out", "side", "entry", "exit", "why", "risk", "gain", "market"]].to_numpy()
        rr, why = randomise(x["m"], raw, 500, 7, 30, 335)
        rg = rr.mean(1) * today
        rn = net_points(rr, why, 1.0, today).mean(1)
        info = {"stop": round((t.risk / t.entry).mean() * today, 1), "target": round((t.gain / t.entry).mean() * today, 1),
                "minutes": round((t.m_out - t.m_in).median())}
        main += [{"rule": name, "as": "index, no costs", **stats(t.gross, t.date), **info,
                  "random_avg": round(rg.mean(), 2), "beats_random_%": round((rg < t.gross.mean()).mean() * 100, 1)},
                 {"rule": name, "as": "futures net pts", **stats(t.net, t.date), "random_avg": round(rn.mean(), 2),
                  "beats_random_%": round((rn < t.net.mean()).mean() * 100, 1)},
                 {"rule": name, "as": "option Rs, no costs", **stats(o.raw, o.date)},
                 {"rule": name, "as": "option Rs net", **stats(o.net, o.date)},
                 {"rule": name, "as": "option Rs net, not expiry day", **stats(o.net[~o.expiry], o.date[~o.expiry])}]
        res[name] = {"priced": f"{len(o)}/{len(t)}", "same_strike_%": round(o.same.mean() * 100), "avg_premium": round(o.buy.mean())}
        years.append(t.groupby(t.date.dt.year)[["gross", "net"]].sum().round().assign(
            trades=t.groupby(t.date.dt.year).size(), option_rs=o.groupby(o.date.dt.year).net.sum().round(), rule=name))
        for cap in (1, 2, 3, 5, 0):
            u = run(x, c, cut, end, today, cap=cap, loss_stop=False)
            v = options(u, q, expiries)
            caps.append({"rule": name, "max_a_day": cap or "none", "trades": len(u), "gross_avg": round(u.gross.mean(), 2),
                         "net_avg": round(u.net.mean(), 2), "net_pts_year": round(u.net.sum() / 4), "option_avg_rs": round(v.net.mean()),
                         "option_rs_year": round(v.net.sum() / 4)})
        u = run(x, c, cut, end, today, cap=0, loss_stop=False)
        nth = (u.groupby("date").cumcount() + 1).clip(upper=4)
        order.append(u.groupby(nth)[["gross", "net"]].mean().round(2).assign(trades=u.groupby(nth).size(), rule=name))
        t.drop(columns="day").round(2).to_csv(OUT / f"range_trades_{name}.csv", index=False)
    for n, f in (("main", pd.DataFrame(main)), ("caps", pd.DataFrame(caps)), ("order", pd.concat(order)), ("years", pd.concat(years))):
        f.to_csv(OUT / f"range_final_{n}.csv", index=n in ("order", "years"))
        print(f.to_string(), "\n")
    (OUT / "range_final_info.json").write_text(json.dumps(res, indent=1))
    print(res)
