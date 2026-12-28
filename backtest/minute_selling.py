"""Expiry-Eve Trend Spread replayed minute by minute on real option prices (Dhan).

Same rules as option_selling.EVE. What changes is the prices: strikes are chosen from the 15:00
quotes, both legs are filled at the 15:01 candle close, and every later minute is
known, so intraday stops can be tested. Settlement is the exchange's official index close.

Rupees are per lot at today's index level (as in option_selling), after charges and slippage.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .dhan_options import load_chain
from .option_selling import OptionCosts

NIFTY_COSTS = OptionCosts()
# Sensex: BSE charges 0.0325% of premium; an index 3.2 times as high needs a larger minimum slip.
SENSEX_COSTS = OptionCosts(exch_pct=0.0325, slip_min=1.0)
LOTS = {"NIFTY": 65, "SENSEX": 20}
STEP = {"NIFTY": 50, "SENSEX": 100}
DECIDE, FILL = "14:59", "15:01"  # candle starts: the last candle complete at 15:00, and the fill


@dataclass
class Trade:
    """One expiry-eve spread with its minute path. Prices are in raw index points."""
    index: str
    eve: pd.Timestamp
    expiry: pd.Timestamp
    typ: str
    short: float
    long: float
    straddle: float
    spot0: float
    ps: float               # short leg fill
    pl: float               # long leg fill
    hedge: str              # "dhan", "nse close" (outside Dhan's range) or "capped"
    settle: float           # official index close on expiry day
    path: pd.DataFrame      # per minute after the fill: spot, s, l, s_seen, l_seen
    scale: float            # today's index level / index level then

    @property
    def credit(self) -> float:
        return self.ps - self.pl

    @property
    def width(self) -> float:
        return abs(self.long - self.short)


def at(chain: pd.DataFrame, ts: pd.Timestamp) -> dict:
    g = chain[chain.time == ts]
    return {t: dict(zip(x.strike, x.close)) for t, x in g.groupby("type")}


def nearest(ks, target: float, step: int, tol: float):
    ks = [k for k in ks if k % step == 0]
    if not ks:
        return None
    k = min(ks, key=lambda x: (abs(x - target), x % (2 * step)))
    return k if abs(k - target) <= tol else None


def leg_path(chain: pd.DataFrame, typ: str, strike: float, minutes: pd.DatetimeIndex) -> pd.Series:
    x = chain[(chain.type == typ) & (chain.strike == strike)]
    return x.set_index("time")["close"].reindex(minutes)


def build_trade(index: str, eve, expiry, side: float, settle: float, ref: float, k: float = 1.0, wing: float = 2.0,
                far_quote=None, chain: pd.DataFrame | None = None, decide: str = DECIDE, fill: str = FILL):
    """side +1 = uptrend (sell puts), -1 = downtrend (sell calls). Returns Trade, or a reason string.

    far_quote(type, target) -> (strike, price) or None supplies hedges beyond Dhan's +/-10 strikes.
    Without it the furthest strike Dhan has is used instead ("capped").
    """
    step, tol = STEP[index], 2.2 * STEP[index]
    ch = load_chain(index, eve, expiry) if chain is None else chain
    if ch.empty:
        return "no data"
    t0, t1 = eve + pd.Timedelta(decide + ":00"), eve + pd.Timedelta(fill + ":00")
    q, f = at(ch, t0), at(ch, t1)
    if not {"CE", "PE"} <= set(q) or not {"CE", "PE"} <= set(f):
        return "no 15:00 quotes"
    spot = float(ch.spot[ch.time == t0].iloc[0])
    both = [x for x in q["CE"] if x in q["PE"]]
    if not both:
        return "no 15:00 quotes"
    k0 = min(both, key=lambda x: abs(q["CE"][x] - q["PE"][x]))
    strad = q["CE"][k0] + q["PE"][k0]
    typ, sgn = ("PE", -1) if side > 0 else ("CE", 1)
    avail = set(q[typ]) & set(f[typ])
    ks = nearest(avail, k0 + sgn * k * strad, step, tol)
    if ks is None:
        return "short strike outside range"
    target = ks + sgn * wing * strad
    kl = nearest(avail, target, step, tol)
    if kl is not None and kl != ks:
        pl, how = f[typ][kl], "dhan"
    else:
        far = far_quote(typ, target) if far_quote else None
        if far:
            (kl, pl), how = far, "nse close"
        else:
            kl = max(avail, key=lambda x: sgn * x)
            if sgn * (kl - ks) < 2 * step:
                return "hedge outside range"
            pl, how = f[typ][kl], "capped"
    ps = f[typ][ks]
    if ps - pl <= 0:
        return "no credit"
    mins = pd.DatetimeIndex(ch.time.unique()).sort_values()
    mins = mins[mins > t1]
    p = pd.DataFrame({"spot": ch.drop_duplicates("time").set_index("time")["spot"].reindex(mins),
                      "s": leg_path(ch, typ, ks, mins), "l": leg_path(ch, typ, kl, mins)})
    p["s_seen"], p["l_seen"] = p.s.notna(), p.l.notna()
    p["spot"] = p.spot.ffill()
    for c, kk, p0 in (("s", ks, ps), ("l", kl, pl)):
        # Out of range: last known price, but never less than what exercise is worth.
        p[c] = np.maximum(p[c].ffill().fillna(p0), np.maximum(0.0, sgn * (p.spot - kk)))
    return Trade(index, eve, expiry, typ, ks, kl, strad, spot, ps, pl, how, settle, p, ref / spot)


@dataclass(frozen=True)
class Exit:
    """When to leave early. All triggers use a candle's close; the exit fills at the NEXT candle's close."""
    spread_x: float | None = None    # spread costs this many times the credit to buy back
    short_x: float | None = None     # short option trades at this many times its selling price
    touch: float | None = None       # index within this many straddles of the short strike (0 = touches it)
    target: float | None = None      # this share of the credit has been earned
    at: str | None = None            # leave at this time ...
    on: str = "expiry"               # ... on "eve" or "expiry" day
    stop_from: str | None = None     # stops act only from this time on expiry day (None = straight away)
    slip_mult: float = 2.0           # stop orders pay this many times the normal slippage
    eod_only: bool = False


HOLD = Exit()


def run_exit(t: Trade, x: Exit = HOLD, c: OptionCosts | None = None) -> dict:
    c = c or (SENSEX_COSTS if t.index == "SENSEX" else NIFTY_COSTS)
    lot, f, p = LOTS[t.index], t.scale, t.path
    sgn = -1 if t.typ == "PE" else 1
    value = (p.s - p.l).to_numpy()
    n = len(p)
    first, reason = n, "settled"

    def earliest(mask, name, active=None):
        nonlocal first, reason
        m = np.asarray(mask)
        if active is not None:
            m = m & active
        i = np.flatnonzero(m[:n - 1]) if n else []
        if len(i) and i[0] < first:
            first, reason = int(i[0]), name

    active = None
    if x.stop_from:
        active = np.asarray(p.index >= t.expiry + pd.Timedelta(x.stop_from + ":00"))
    if x.spread_x:
        earliest(value >= x.spread_x * t.credit, "stop", active)
    if x.short_x:
        earliest(p.s >= x.short_x * t.ps, "stop", active)
    if x.touch is not None:
        earliest(sgn * (t.short - p.spot) <= x.touch * t.straddle, "stop", active)
    if x.target:
        earliest(value <= (1 - x.target) * t.credit, "target")
    if x.at:
        day = t.eve if x.on == "eve" else t.expiry
        earliest(p.index >= day + pd.Timedelta(x.at + ":00"), "time")

    fees = c.leg(t.ps * f, False, lot) + c.leg(t.pl * f, True, lot)
    slip = c.slip(t.ps * f) + c.slip(t.pl * f)
    if first < n:
        s, l = float(p.s.iloc[first + 1]), float(p.l.iloc[first + 1])
        when = p.index[first + 1]
        fees += c.leg(s * f, True, lot) + c.leg(l * f, False, lot)
        slip += (x.slip_mult if reason == "stop" else 1.0) * (c.slip(s * f) + c.slip(l * f))
    else:
        s, l = (max(0.0, sgn * (t.settle - k)) for k in (t.short, t.long))
        when = t.expiry
        fees += l * f * lot * c.stt_exercise_pct / 100
    debit = s - l
    gross = (t.credit - debit) * f * lot
    worst = (t.credit - value.max()) * f * lot if n else np.nan
    return {"index": t.index, "entry_date": t.eve, "exit_date": t.expiry, "exit_time": when, "type": t.typ,
            "short": t.short, "long": t.long, "hedge": t.hedge, "spot": t.spot0, "straddle": t.straddle * f,
            "credit": t.credit * f, "debit": debit * f, "reason": reason, "gross": gross,
            "costs": fees + slip * lot, "net": gross - fees - slip * lot, "worst_minute": worst,
            "max_loss": (t.width - t.credit) * f * lot}


def run_all(trades: list[Trade], x: Exit = HOLD, c: OptionCosts | None = None) -> pd.DataFrame:
    return pd.DataFrame([run_exit(t, x, c) for t in trades])


def double_slip(c: OptionCosts, m: float) -> OptionCosts:
    return replace(c, slip_pct=c.slip_pct * m, slip_min=c.slip_min * m)
