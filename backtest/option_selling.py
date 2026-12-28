"""Backtest of Nifty weekly option selling on real NSE end-of-day option prices.

One decision a day at 15:00 IST. Signals use index minutes up to 15:00 only. Fills use the
option's official closing price, which NSE computes from the last half hour of trading
(15:00-15:30), so a 15:00 decision can be filled at about that price. Nothing is assumed
about option prices during the day: stops and targets are checked once a day, at the close.

Strikes are placed in units of the ATM straddle (the market's own expected move), so no
greeks are needed. Every trade is rescaled to today's index level and one lot, so 2019
(Nifty 11,000) and 2026 (Nifty 25,000) count equally.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from tradebot.indicators import atr, session_bars, ut_bot_stop
from .data import RAW_DIR, load_1min
from .options_data import INDEX, OPTIONS

LOT = 65
MIN_LOTS = 500
IS_END = pd.Timestamp("2022-12-31")


@dataclass(frozen=True)
class OptionCosts:
    """Dhan index-option charges, Dec 2026. Percentages are of premium turnover."""
    brokerage: float = 20.0
    stt_sell_pct: float = 0.15
    exch_pct: float = 0.03553
    sebi_pct: float = 0.0001
    stamp_buy_pct: float = 0.003
    gst_pct: float = 18.0
    stt_exercise_pct: float = 0.15   # on intrinsic value, long legs exercised at expiry
    slip_pct: float = 1.0            # slippage per leg, % of its price ...
    slip_min: float = 0.3            # ... but at least this many points

    def slip(self, px: float) -> float:
        return max(self.slip_min, px * self.slip_pct / 100)

    def leg(self, px: float, buy: bool, qty: int = LOT) -> float:
        t = px * qty
        fee = self.brokerage + t * (self.exch_pct + self.sebi_pct) / 100
        return fee * (1 + self.gst_pct / 100) + t * (self.stamp_buy_pct if buy else self.stt_sell_pct) / 100


COSTS = OptionCosts()


@dataclass(frozen=True)
class Params:
    entry: int = 4            # sessions before expiry when the trade is opened
    exit: int = 1             # sessions before expiry when it is closed at the latest (0 = settle)
    k: float = 0.75           # short strike distance from ATM, in straddles
    wing: float | None = 1.0  # long strike distance beyond the short, in straddles (None = naked)
    side: str = "both"        # both | put | call | ut15 | ut75 | utD (with the trend) | anti75
    gate: float = 0.0         # minimum implied / realised move ratio
    stop: float | None = None  # close when cost to close >= stop x credit (daily check)
    target: float | None = None  # close when target share of credit is earned (daily check)
    monthly: bool = False     # trade only the month's last expiry (entry/exit still in sessions)
    hedge_next: bool = False  # buy the wing in the following expiry instead (diagonal)
    flip: bool = False        # close when the trend signal turns against the sold side


class Market:
    """Fast lookups: option closes, spot, trend and realised move per session."""

    def __init__(self, opt: pd.DataFrame, idx: pd.DataFrame, sig: pd.DataFrame):
        o = opt[opt["type"].isin(["CE", "PE"])]
        self.dates = pd.DatetimeIndex(sorted(o["date"].unique()))
        self.pos = {d: i for i, d in enumerate(self.dates)}
        o = o[(o["expiry"] - o["date"]).dt.days <= 45]
        self.px: dict = {}
        self.liquid: dict = {}  # strikes with at least MIN_LOTS traded that day; only these are opened
        self.expiries: dict = {}
        for (d, e), g in o.groupby(["date", "expiry"], sort=True):
            t = g[g["contracts"] > 0]
            self.px[(d, e)] = {
                "CE": dict(zip(t.strike[t.type == "CE"], t.close[t.type == "CE"])),
                "PE": dict(zip(t.strike[t.type == "PE"], t.close[t.type == "PE"]))}
            b = t[t["contracts"] >= MIN_LOTS]
            self.liquid[(d, e)] = {y: dict(zip(b.strike[b.type == y], b.close[b.type == y])) for y in ("CE", "PE")}
            self.expiries.setdefault(d, []).append(e)
        self.spot = idx["nifty_close"].to_dict()
        self.ref = float(idx["nifty_close"].iloc[-1])
        self.sig = sig
        self.all_expiries = sorted({e for v in self.expiries.values() for e in v if e in self.pos})
        last = {}
        for e in self.all_expiries:
            last[(e.year, e.month)] = e
        end = self.dates[-1]
        self.monthlies = [e for (y, mth), e in last.items() if (y, mth) != (end.year, end.month)]

    def quote(self, d, e, typ, k):
        return self.px.get((d, e), {}).get(typ, {}).get(k)

    def atm(self, d, e):
        """(forward-ish ATM strike, straddle): the 50-strike with the closest call and put."""
        p = self.px.get((d, e))
        if not p:
            return None
        both = [k for k in p["CE"] if k in p["PE"] and abs(k - self.spot[d]) < 0.03 * self.spot[d]]
        if not both:
            return None
        k = min(both, key=lambda x: abs(p["CE"][x] - p["PE"][x]))
        return k, p["CE"][k] + p["PE"][k]


def daily_signals(df1: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Per session, known at 15:00: UT Bot trend on 15-min, 75-min and daily bars, and the
    realised daily move (20-day EWMA std of 15:00-to-15:00 returns, overnight included)."""
    d = df1.tz_localize(None)
    d = d[(d.index.time >= pd.Timestamp("09:15").time()) & (d.index.time < pd.Timestamp("15:30").time())]
    out = pd.DataFrame(index=sessions)
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    for name, n in [("ut15", 15), ("ut75", 75)]:
        b = session_bars(d, n)
        st = pd.Series(np.sign(b["close"] - ut_bot_stop(b["close"], atr(b, 10), 3.0)), index=b.index)
        st = st[st.index.time <= pd.Timestamp("15:00").time()]
        out[name] = st.groupby(st.index.normalize()).last().reindex(sessions)
        if n == 75:  # as first run: candle boundaries sliding 15 minutes a day (see session_bars)
            b = d.resample("75min", origin="start_day", offset="15min", label="right", closed="left").agg(agg).dropna()
            st = pd.Series(np.sign(b["close"] - ut_bot_stop(b["close"], atr(b, 10), 3.0)), index=b.index)
            st = st[st.index.time <= pd.Timestamp("15:00").time()]
            out["ut75_sliding"] = st.groupby(st.index.normalize()).last().reindex(sessions)
    # Daily bars that end at 15:00: from 15:00 yesterday to 15:00 today
    lab = d.index.normalize()
    late = d.index.time >= pd.Timestamp("15:00").time()
    days = pd.DatetimeIndex(sorted(lab.unique()))
    nxt = dict(zip(days[:-1], days[1:]))
    key = pd.Series(lab, index=d.index)
    key[late] = [nxt.get(x, pd.NaT) for x in lab[late]]
    b = d.groupby(key.to_numpy()).agg(agg)
    out["utD"] = pd.Series(np.sign(b["close"] - ut_bot_stop(b["close"], atr(b, 10), 2.0)), index=b.index).reindex(sessions)
    r = np.log(b["close"]).diff()
    out["rv"] = np.sqrt((r ** 2).ewm(halflife=10, min_periods=20).mean()).reindex(sessions)
    return out.ffill()


def load_market() -> Market:
    opt, idx = pd.read_parquet(OPTIONS), pd.read_parquet(INDEX)
    sessions = pd.DatetimeIndex(sorted(opt["date"].unique()))
    return Market(opt, idx, daily_signals(load_1min(RAW_DIR), sessions))


def nearest(quotes: dict, target: float, tol: float = 110.0):
    ks = [k for k in quotes if k % 50 == 0]
    if not ks:
        return None
    k = min(ks, key=lambda x: (abs(x - target), x % 100))
    return k if abs(k - target) <= tol else None


def pick_legs(m: Market, d, e, p: Params):
    """[(type, strike, qty, expiry)] with qty -1 short, +1 long; None when the trade is not taken."""
    a = m.atm(d, e)
    if a is None:
        return None
    k0, strad = a
    s = m.sig.loc[d]
    if p.gate:
        # A fair ATM straddle is worth about 0.8 x the expected move to expiry.
        n = m.pos[e] - m.pos[d]
        fair = 0.8 * s["rv"] * np.sqrt(n) * m.spot[d]
        if not (strad / fair >= p.gate):
            return None
    if p.side in ("both", "put", "call"):
        sides = {"both": ["PE", "CE"], "put": ["PE"], "call": ["CE"]}[p.side]
    else:
        t = s["ut75"] * -1 if p.side == "anti75" else s[p.side]
        if not t or np.isnan(t):
            return None
        sides = ["PE"] if t > 0 else ["CE"]
    eh = e
    if p.hedge_next:
        later = [x for x in m.expiries[d] if x > e]
        if not later:
            return None
        eh = later[0]
    legs = []
    for typ in sides:
        sgn = -1 if typ == "PE" else 1
        q = m.liquid[(d, e)][typ]
        ks = nearest(q, k0 + sgn * p.k * strad)
        if ks is None:
            return None
        legs.append((typ, ks, -1, e))
        if p.wing is not None:
            kw = nearest(m.liquid[(d, eh)][typ], ks + sgn * p.wing * strad)
            if kw is None or (kw == ks and eh == e):
                return None
            legs.append((typ, kw, 1, eh))
    return legs, strad


def simulate(m: Market, p: Params, c: OptionCosts = COSTS, start=None, end=None) -> pd.DataFrame:
    rows = []
    for e in (m.monthlies if p.monthly else m.all_expiries):
        i_e = m.pos[e]
        i0 = i_e - p.entry
        if i0 < 0:
            continue
        d0 = m.dates[i0]
        if (start is not None and d0 < pd.Timestamp(start)) or (end is not None and d0 > pd.Timestamp(end)):
            continue
        if (d0, e) not in m.px:
            continue
        picked = pick_legs(m, d0, e, p)
        if picked is None:
            continue
        legs, strad = picked
        f = m.ref / m.spot[d0]  # rescale to today's index level
        entry = [m.quote(d0, x, t, k) for t, k, _, x in legs]
        credit = -sum(q * x for (_, _, q, _), x in zip(legs, entry))
        if credit <= 0 and not p.hedge_next:
            continue
        fees = sum(c.leg(x * f, q > 0) for (_, _, q, _), x in zip(legs, entry))
        slip = sum(c.slip(x * f) for x in entry)
        worst = 0.0
        reason, last = "time", None
        for i in range(i0 + 1, i_e - p.exit + 1):
            d = m.dates[i]
            if i == i_e:  # cash settlement at intrinsic value
                s = m.spot[d]
                last = [max(0.0, (s - k) if t == "CE" else (k - s)) for t, k, _, _ in legs]
                reason = "expiry"
                break
            q_ = [m.quote(d, x, t, k) for t, k, _, x in legs]
            if any(x is None for x in q_):
                # An untraded far strike: value it at the previous close, or a tick.
                q_ = [x if x is not None else (last[j] if last else 0.05) for j, x in enumerate(q_)]
            last = q_
            debit = -sum(q * x for (_, _, q, _), x in zip(legs, q_))
            worst = min(worst, credit - debit)
            if p.stop and debit >= p.stop * credit:
                reason = "stop"
                break
            if p.target and debit <= (1 - p.target) * credit:
                reason = "target"
                break
            if p.flip and p.side.startswith("ut"):
                t = m.sig.loc[d, p.side]
                if t and (t > 0) != (legs[0][0] == "PE"):
                    reason = "flip"
                    break
        debit = -sum(q * x for (_, _, q, _), x in zip(legs, last))
        worst = min(worst, credit - debit)
        if reason == "expiry":
            fees += sum(x * f * LOT * c.stt_exercise_pct / 100 for (_, _, q, _), x in zip(legs, last) if q > 0)
        else:
            fees += sum(c.leg(x * f, q < 0) for (_, _, q, _), x in zip(legs, last))
            slip += sum(c.slip(x * f) for x in last)
        width = max((abs(legs[j + 1][1] - legs[j][1]) for j in range(0, len(legs), 2)), default=0) if p.wing else np.nan
        gross = (credit - debit) * f * LOT
        rows.append({
            "entry_date": d0, "exit_date": d, "expiry": e, "spot": m.spot[d0],
            "legs": " ".join(f"{'-' if q < 0 else '+'}{k:g}{t}" for t, k, q, _ in legs),
            "side": "both" if len({t for t, *_ in legs}) == 2 else legs[0][0],
            "credit": credit * f, "debit": debit * f, "straddle": strad * f, "width": width * f,
            "reason": reason, "gross": gross, "costs": fees + slip * LOT,
            "net": gross - fees - slip * LOT, "worst_close": worst * f * LOT,
            "max_loss": (width - credit) * f * LOT if p.wing else np.nan})
    return pd.DataFrame(rows)


def stats(t: pd.DataFrame, years: float | None = None) -> dict:
    if t.empty:
        return {"trades": 0}
    n = t["net"]
    eq = n.cumsum()
    dd = (eq - eq.cummax().clip(lower=0)).min()
    yrs = years or max((t.exit_date.max() - t.entry_date.min()).days / 365.25, 0.5)
    m = n.mean() / n.std() if len(n) > 1 and n.std() > 0 else np.nan
    win, loss = n[n > 0].sum(), -n[n < 0].sum()
    return {"trades": len(t), "win_pct": round(100 * (n > 0).mean(), 1),
            "pf": round(win / loss, 2) if loss else np.inf,
            "avg_net": round(n.mean()), "avg_gross": round(t.gross.mean()), "avg_cost": round(t.costs.mean()),
            "net_per_year": round(n.sum() / yrs), "max_dd": round(dd), "worst": round(n.min()),
            "t_stat": round(m * np.sqrt(len(n)), 2), "sharpe": round(m * np.sqrt(len(n) / yrs), 2)}


# Chosen on 2019-2022 data only, before any 2023+ result was looked at.
LADDER_ENTRIES = (22, 17, 12)
LADDER = Params(entry=22, exit=5, k=1.0, wing=1.0, side="ut75", stop=3.0, monthly=True)


# Monthly put-spread ladder. The put side was picked after the trend version failed on 2023+,
# so Bank Nifty monthlies (2016-2024) are its only untouched check.
PUT_LADDER = Params(entry=22, exit=5, k=1.0, wing=1.0, side="put", stop=3.0, monthly=True)


def simulate_ladder(m: Market, p: Params = LADDER, c: OptionCosts = COSTS, start=None, end=None,
                    entries=LADDER_ENTRIES) -> pd.DataFrame:
    """One independent spread per entry day, all in the same monthly expiry."""
    from dataclasses import replace
    parts = [simulate(m, replace(p, entry=e), c, start, end).assign(tranche=e) for e in entries]
    parts = [x for x in parts if len(x)]
    if not parts:
        return pd.DataFrame()
    t = pd.concat(parts)
    return t.sort_values(["exit_date", "entry_date"], ignore_index=True)


# Second design, fixed before looking at any index other than Nifty. Picked with BOTH Nifty
# periods visible (the ladder above failed on 2023+), so Nifty 2023+ is not a clean test of it;
# the other indices are. Sold at the close one session before weekly expiry, held to settlement.
EVE = Params(entry=1, exit=0, k=1.0, wing=2.0, side="ut75")


def load_other(symbol: str, nifty: Market) -> Market:
    """Weekly options of another NSE index, with Nifty's trend signal and Nifty's notional."""
    from .options_data import OTHER_DIR
    opt = pd.concat([pd.read_parquet(f) for f in sorted(OTHER_DIR.glob("*.parquet"))], ignore_index=True)
    opt = opt[opt["symbol"] == symbol]
    idx = opt.groupby("date")["spot"].first().rename("nifty_close").to_frame()
    sessions = pd.DatetimeIndex(sorted(opt["date"].unique()))
    m = Market(opt, idx, daily_signals(load_1min(RAW_DIR), sessions))
    m.ref = nifty.ref
    return m
