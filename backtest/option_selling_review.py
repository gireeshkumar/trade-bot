"""Deep review of the expiry-eve trend spread. Writes docs/option_selling_review.md.

    python -m backtest.option_selling_review     # about 1 minute, needs the data from the report

It checks the backtest's own mechanics, then tries the obvious improvements. An idea is kept
only if it helps on Nifty AND on the other indices' weekly options.
"""
from __future__ import annotations

from dataclasses import replace
from math import erf, exp, pi, sqrt

import numpy as np
import pandas as pd

from .data import RAW_DIR, load_1min
from .option_selling import (COSTS, EVE, LOT, PUT_LADDER, Market, load_market, load_other, simulate,
                             simulate_ladder, stats)
from .options_data import OPTIONS, OTHERS
from .run import OUT, df_md

HORIZONS = (1, 2, 3, 5, 10, 20)
KEEP = ["trades", "win_pct", "pf", "avg_net", "t_stat", "max_dd", "worst"]


def add_signals(m: Market, minute_1500: pd.Series | None = None) -> None:
    """Momentum signs over several horizons. l = closes up to yesterday, c = today's close
    (30 minutes of look-ahead, for comparison only), m = the 15:00 price (Nifty only)."""
    cl = pd.Series(m.spot).sort_index()
    fams = {"c": (cl, 0), "l": (cl, 1)}
    if minute_1500 is not None:
        fams["m"] = (minute_1500.reindex(m.sig.index).ffill(), 0)
    for tag, (px, lag) in fams.items():
        for n in HORIZONS:
            m.sig[f"{tag}{n}"] = np.sign(px - px.shift(n)).shift(lag).reindex(m.sig.index)
        tot = m.sig[[f"{tag}{n}" for n in HORIZONS]].sum(axis=1)
        m.sig[f"{tag}_all"] = np.sign(tot)
        m.sig[f"{tag}_against"] = -np.sign(tot)
    s = m.sig
    s["agree"] = np.where(s.ut75 == s.utD, s.ut75, 0)


def row(t: pd.DataFrame) -> dict:
    return {k: stats(t).get(k) for k in KEEP} if len(t) > 1 else {"trades": len(t)}


def both(markets: dict, p) -> tuple[pd.DataFrame, pd.DataFrame]:
    n = simulate(markets["NIFTY"], p)
    o = pd.concat([simulate(m, p).assign(symbol=k) for k, m in markets.items() if k != "NIFTY"])
    return n, o.sort_values("exit_date", ignore_index=True)


def side_by_side(markets: dict, variants: dict) -> pd.DataFrame:
    out = []
    for name, p in variants.items():
        n, o = both(markets, p)
        a, b = row(n), row(o)
        out.append({"variant": name, "Nifty trades": a["trades"], "Nifty pf": a.get("pf"), "Nifty avg": a.get("avg_net"),
                    "Nifty worst": a.get("worst"), "others trades": b["trades"], "others pf": b.get("pf"),
                    "others avg": b.get("avg_net"), "others worst": b.get("worst")})
    return pd.DataFrame(out)


def overnight_vs_expiry_day(t: pd.DataFrame, m: Market, opt: pd.DataFrame) -> pd.DataFrame:
    """Split each trade's gross P&L at the expiry-day open, using the legs' real opening prices."""
    ox = opt.set_index(["date", "expiry", "type", "strike"])["open"].sort_index()
    rows = []
    for r in t.itertuples():
        f = m.ref / r.spot
        s, w = r.legs.split()
        typ, ks, kw = s[-2:], float(s[1:-2]), float(w[1:-2])
        o_s = ox.get((r.expiry, r.expiry, typ, ks), np.nan)
        o_w = ox.get((r.expiry, r.expiry, typ, kw), 0.05)
        if not o_s > 0:
            continue
        night = r.credit * LOT - (o_s - max(o_w, 0.05)) * f * LOT
        rows.append({"overnight": night, "expiry day": r.gross - night})
    d = pd.DataFrame(rows)
    return pd.DataFrame({c: {"avg per trade": round(d[c].mean()), "share of profit %": round(100 * d[c].sum() / d.sum().sum()),
                             "worst": round(d[c].min()), "win %": round(100 * (d[c] > 0).mean(), 1)} for c in d}).T


def _normal_option(dist: float, sd: float) -> float:
    if sd <= 0:
        return max(0.0, -dist)
    z = dist / sd
    return sd * (exp(-z * z / 2) / sqrt(2 * pi) - z * (1 - 0.5 * (1 + erf(z / sqrt(2)))))


def strike_stop(t: pd.DataFrame, m: Market, mins: pd.DataFrame, opt: pd.DataFrame, overnight_min: float = 75.0,
                stress: float = 1.0) -> pd.DataFrame:
    """Buy the short option back when Nifty first touches its strike on expiry day.

    There are no intraday option prices, so the buy-back price is MODELLED: a normal-model
    option whose volatility comes from the entry straddle, scaled by the time left. `stress`
    1.0 assumes implied volatility does not rise on the touch, which flatters the stop.
    A gap through the strike is filled at the option's real opening price if that is higher.
    """
    days = {k: g for k, g in mins.groupby(mins.index.normalize())}
    ox = opt.set_index(["date", "expiry", "type", "strike"])["open"].sort_index()
    net = []
    for r in t.itertuples():
        g = days.get(r.expiry)
        f = m.ref / r.spot
        s, w = r.legs.split()
        typ, ks, kw = s[-2:], float(s[1:-2]), float(w[1:-2])
        sgn = 1 if typ == "CE" else -1
        hit = np.nonzero(((g.high if typ == "CE" else g.low).to_numpy() - ks) * sgn >= 0)[0] if g is not None else []
        if len(hit) == 0:
            net.append(r.net)
            continue
        j = hit[0]
        sd = (r.straddle / f / 0.8) * sqrt((375 - j) / (375 + overnight_min)) * stress
        v = _normal_option((ks - (g.open.iloc[0] if j == 0 else ks)) * sgn, sd)
        if j == 0:
            v = max(v, ox.get((r.expiry, r.expiry, typ, ks), 0.0))
        fill = v * 1.02 + 1.0
        wing = max(0.0, (m.spot[r.expiry] - kw) * sgn)
        net.append((r.credit / f - fill + wing) * f * LOT - r.costs - COSTS.leg(fill * f, True))
    return t.assign(net=net)


def monthly(t: pd.DataFrame) -> pd.Series:
    return t.groupby(t.exit_date.dt.to_period("M")).net.sum()


def portfolio(streams: dict) -> pd.DataFrame:
    idx = None
    for s in streams.values():
        idx = s.index if idx is None else idx.union(s.index)
    out = {}
    for name, s in streams.items():
        s = s.reindex(idx, fill_value=0.0)
        eq = s.cumsum()
        out[name] = {"net per year": round(s.mean() * 12), "sharpe": round(s.mean() / s.std() * sqrt(12), 2),
                     "max drawdown": round((eq - eq.cummax().clip(lower=0)).min()), "worst month": round(s.min()),
                     "losing months %": round(100 * (s < 0).mean()),
                     "sharpe 2019-22": round(s[:"2022-12"].mean() / s[:"2022-12"].std() * sqrt(12), 2),
                     "sharpe 2023-26": round(s["2023-01":].mean() / s["2023-01":].std() * sqrt(12), 2)}
    return pd.DataFrame(out).T.rename_axis("portfolio").reset_index()


def main() -> None:
    nifty = load_market()
    mins = load_1min(RAW_DIR).tz_localize(None)
    mins = mins[(mins.index.time >= pd.Timestamp("09:15").time()) & (mins.index.time < pd.Timestamp("15:30").time())]
    p15 = mins[mins.index.time == pd.Timestamp("14:59").time()].close
    p15.index = p15.index.normalize()
    add_signals(nifty, p15)
    markets = {"NIFTY": nifty}
    for s in OTHERS:
        markets[s] = load_other(s, nifty)
        add_signals(markets[s])
    opt = pd.read_parquet(OPTIONS)
    opt = opt[opt.type.isin(["CE", "PE"])]
    eve = simulate(nifty, EVE)

    # 1. mechanics
    x = opt[opt.date == opt.expiry].copy()
    x["spot"] = x.date.map(nifty.spot)
    x["intr"] = np.where(x.type == "CE", x.spot - x.strike, x.strike - x.spot)
    x = x[(x.intr > 20) & (x.contracts > 0)]
    settle_gap = (x.close - x.intr).groupby(x.date).median()
    split = overnight_vs_expiry_day(eve, nifty, opt)

    # 2. is the trend side real?
    sig = {}
    for name in ["ut75", "ut15", "utD"] + [f"{g}{n}" for g in "ml" for n in HORIZONS] + ["l_all", "l_against", "put", "call"]:
        if name in nifty.sig or name in ("put", "call"):
            sig[name] = replace(EVE, side=name)
    sig_tbl = side_by_side(markets, {k: v for k, v in sig.items() if not k.startswith("m")})
    nifty_only = pd.DataFrame([{"signal": k, **row(simulate(nifty, v))} for k, v in sig.items() if k.startswith("m")])

    # 3. candidate improvements
    ideas = side_by_side(markets, {
        "Current rules": EVE,
        "Only when implied move >= recent realised move": replace(EVE, gate=1.0),
        "Only when 75-min and daily trend agree": replace(EVE, side="agree"),
        "Strikes closer (0.75 straddle)": replace(EVE, k=0.75),
        "Strikes further (1.25 straddle)": replace(EVE, k=1.25),
        "Narrow hedge (1 straddle wide)": replace(EVE, wing=1.0),
        "Wide hedge (3 straddles wide)": replace(EVE, wing=3.0),
        "No hedge (naked)": replace(EVE, wing=None),
        "Enter one day earlier": replace(EVE, entry=2),
        "Sell both sides": replace(EVE, side="both"),
    })
    rng = np.random.default_rng(0)
    agree_n = len(simulate(nifty, replace(EVE, side="agree")))
    pf = []
    for _ in range(3000):
        v = eve.net.to_numpy()[rng.random(len(eve)) < agree_n / len(eve)]
        pf.append(v[v > 0].sum() / -v[v < 0].sum())
    stops = pd.DataFrame([{"variant": "Hold to settlement (current)", **row(eve)},
                          {"variant": "Buy back at the strike, calm prices", **row(strike_stop(eve, nifty, mins, opt))},
                          {"variant": "Buy back at the strike, volatility up 25%", **row(strike_stop(eve, nifty, mins, opt, stress=1.25))}])

    # 4. a second, slower engine
    lad = {k: simulate_ladder(markets[k], PUT_LADDER) for k in ("NIFTY", "BANKNIFTY")}
    call = {k: simulate_ladder(markets[k], replace(PUT_LADDER, side="call")) for k in ("NIFTY", "BANKNIFTY")}
    n, b = lad["NIFTY"], lad["BANKNIFTY"]
    lad_tbl = pd.DataFrame([
        {"test": "Nifty 2019-22 puts", **row(n[n.entry_date < "2023"])}, {"test": "Nifty 2023-26 puts", **row(n[n.entry_date >= "2023"])},
        {"test": "Bank Nifty 2016-18 puts", **row(b[b.entry_date < "2019-02"])}, {"test": "Bank Nifty 2019-24 puts", **row(b[b.entry_date >= "2019-02"])},
        {"test": "Nifty calls, all years", **row(call["NIFTY"])}, {"test": "Bank Nifty calls, all years", **row(call["BANKNIFTY"])}])
    e_m, l_m = monthly(eve), monthly(n)
    idx = e_m.index.union(l_m.index)
    e_m, l_m = e_m.reindex(idx, fill_value=0.0), l_m.reindex(idx, fill_value=0.0)
    port = portfolio({"Expiry-eve spread, 1 lot": e_m, "Monthly put ladder, 3 x 1 lot": l_m,
                      "Expiry-eve 2 lots + ladder": 2 * e_m + l_m})
    yr = pd.DataFrame({"expiry-eve x2": (2 * e_m).groupby(e_m.index.year).sum(), "put ladder": l_m.groupby(l_m.index.year).sum()})
    yr["together"] = yr.sum(axis=1)
    n.to_csv(OUT / "results" / "put_ladder_trades.csv", index=False, float_format="%.2f")

    text = f"""# Deep review of the expiry-eve trend spread

Generated by `python -m backtest.option_selling_review`. Rupees per lot (65), after costs, at today's index level.
"Others" are Bank, Fin and Midcap Nifty weekly options up to November 2024.

## 1. Mechanics

- Settlement: on {len(settle_gap)} expiry days, in-the-money options closed a median {settle_gap.median():.2f} points from
  (index close - strike), so settling at the index close matches NSE.
- Look-ahead: the trend uses bars that end by 15:00; fills are the 15:00-15:30 official close.
- Where the money is made (split at the expiry-day open, real opening prices):

{df_md(split.rename_axis("part").reset_index())}

## 2. Does selling the trend side matter?

Signals: ut* = UT Bot on Nifty; lN = sign of the close-to-close move over N days, known the day
before; l_all = majority of those; l_against = the opposite side; put / call = always that side.

{df_md(sig_tbl)}

On Nifty with the 15:00 price (mN):

{df_md(nifty_only)}

## 3. Candidate improvements

{df_md(ideas)}

Skipping weeks at random to keep {agree_n} of {len(eve)} Nifty trades gives PF {np.percentile(pf, 50):.2f} at the median and
{np.percentile(pf, 90):.2f} at the 90th percentile, so the "agree" filter's Nifty gain is within noise.

Intraday stop on Nifty (buy-back price is modelled, see `strike_stop`):

{df_md(stops)}

## 4. A second engine: monthly put-spread ladder

Sell a put spread 22, 17 and 12 sessions before monthly expiry (short 1 straddle out, hedge 1 straddle
further), close 5 sessions before expiry, or when it costs 3x the credit to close (daily check).

{df_md(lad_tbl)}

Monthly P&L correlation with the expiry-eve spread on Nifty: {e_m.corr(l_m):.2f}.

{df_md(port)}

{df_md(yr.round(0).astype(int).rename_axis("year").reset_index())}
"""
    (OUT / "option_selling_review.md").write_text(text)


if __name__ == "__main__":
    main()
