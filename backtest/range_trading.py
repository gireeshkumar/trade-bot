"""Buy support / sell resistance on Nifty, intraday. Rules: docs/range_trading_plan.md.

    python -m backtest.range_trading grid    # 2017-2022 only
    python -m backtest.range_trading final   # finalists on the unseen years, random runs, option prices

Needs numba. Option minutes are read from OPT_DIR (Dhan data, not in the repository).
"""
from __future__ import annotations

import itertools
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

from .data import DATA_DIR, load_1min

OUT = Path(__file__).resolve().parent.parent / "docs" / "results"
OPT_DIR = Path(os.environ.get("OPT_DIR", DATA_DIR / "dhan" / "NIFTY"))
LEVELS = ["prev", "range", "swing"]
ATR_N, SWING_K, SWING_DAYS, TOL, NEAR = 14, 6, 5, 0.0005, 0.25
LOT = 65


# ---------------------------------------------------------------- data
def bars() -> dict:
    """Full sessions as arrays: m[day, minute 0..374, ohlc] and b[day, bar 0..74, ohlc]."""
    d = load_1min()
    d.index = d.index.tz_localize(None)
    mi = d.index.hour * 60 + d.index.minute - 555
    d = d[(mi >= 0) & (mi < 375)]
    mi = d.index.hour * 60 + d.index.minute - 555
    day = d.index.normalize()
    n = pd.Series(1, index=day).groupby(level=0).size()
    days = n[n >= 350].index
    keep = day.isin(days)
    d, mi, day = d[keep], mi[keep], day[keep]
    m = np.full((len(days), 375, 4), np.nan)
    m[days.get_indexer(day), mi] = d[["open", "high", "low", "close"]].to_numpy()
    for i in range(len(days)):            # a missing minute repeats the last close
        for j in range(375):
            if np.isnan(m[i, j, 3]):
                m[i, j] = m[i, j - 1, 3] if j else m[i][~np.isnan(m[i, :, 0])][0, 0]
    q = m.reshape(len(days), 75, 5, 4)
    b = np.stack([q[:, :, 0, 0], q[:, :, :, 1].max(2), q[:, :, :, 2].min(2), q[:, :, 4, 3]], axis=2)
    return {"days": days, "m": m, "b": b}


def features(x: dict) -> dict:
    """Everything indexed [day, bar] uses candles up to and including that bar."""
    b = x["b"]
    nd = len(b)
    f = b.reshape(-1, 4)
    pc = np.r_[f[0, 3], f[:-1, 3]]
    tr = np.maximum(f[:, 1], pc) - np.minimum(f[:, 2], pc)
    atr = pd.Series(tr).ewm(alpha=1 / ATR_N, adjust=False).mean().to_numpy().reshape(nd, 75)
    hi, lo = np.maximum.accumulate(b[:, :, 1], 1), np.minimum.accumulate(b[:, :, 2], 1)
    drange = pd.Series(hi[:, -1] - lo[:, -1]).rolling(10).mean().shift().to_numpy()
    c = b[:, :, 3]
    er = np.full((nd, 75), np.inf)
    for t in range(12, 75):
        path = np.abs(np.diff(c[:, t - 12:t + 1], axis=1)).sum(1)
        er[:, t] = np.abs(c[:, t] - c[:, t - 12]) / np.maximum(path, 1e-9)
    side = (er <= 0.35) & ((hi - lo) <= drange[:, None])
    sup, res = np.full((3, nd, 75), np.nan), np.full((3, nd, 75), np.nan)
    H, L, C = hi[:, -1], lo[:, -1], c[:, -1]
    for d in range(1, nd):
        p = (H[d - 1] + L[d - 1] + C[d - 1]) / 3
        lv = np.array([H[d - 1], L[d - 1], p, 2 * p - H[d - 1], 2 * p - L[d - 1],
                       p - (H[d - 1] - L[d - 1]), p + (H[d - 1] - L[d - 1])])
        for t in range(75):
            u, o = lv[lv < c[d, t]], lv[lv > c[d, t]]
            sup[0, d, t] = u.max() if len(u) else np.nan
            res[0, d, t] = o.min() if len(o) else np.nan
    for t in range(11, 75):               # bar 11 closes at 10:15
        s, r = lo[:, t - 6], hi[:, t - 6]
        sup[1, :, t] = np.where(s < c[:, t], s, np.nan)
        res[1, :, t] = np.where(r > c[:, t], r, np.nan)
    _swing(f, nd, sup[2], res[2])
    return {**x, "atr": atr, "side": side, "sup": sup, "res": res}


@njit(cache=True)
def _swing(f, nd, sup, res):
    n = len(f)
    k = SWING_K
    price = np.empty(2 * n)
    seen = np.empty(2 * n, np.int64)      # bar at which the turning point became known
    np_ = 0
    first = 0
    for i in range(n):
        j = i - k
        if j >= k:
            if f[j, 1] >= f[j - k:i + 1, 1].max():
                price[np_], seen[np_] = f[j, 1], j
                np_ += 1
            if f[j, 2] <= f[j - k:i + 1, 2].min():
                price[np_], seen[np_] = f[j, 2], j
                np_ += 1
        d, t = i // 75, i % 75
        while first < np_ and seen[first] < (d - SWING_DAYS) * 75:
            first += 1
        c = f[i, 3]
        bs, br = -1.0, 1e18
        for a in range(first, np_):
            s = 0.0
            m = 0
            for e in range(first, np_):
                if abs(price[e] - price[a]) <= TOL * price[a]:
                    s += price[e]
                    m += 1
            if m >= 2:
                v = s / m
                if bs < v < c:
                    bs = v
                if c < v < br:
                    br = v
        if d >= SWING_DAYS:
            if bs > 0:
                sup[d, t] = bs
            if br < 1e17:
                res[d, t] = br


# ---------------------------------------------------------------- simulator
@njit(cache=True)
def _exit(m, j, at_open, side, stop, tgt):
    """Walk minutes from j. Returns minute, price, reason (0 stop, 1 target, 2 time)."""
    for q in range(j, 360):
        o, h, l = m[q, 0], m[q, 1], m[q, 2]
        fresh = q == j and not at_open    # filled inside this minute: no target credit yet
        if side > 0:
            if l <= stop:
                return q, (stop if fresh else min(o, stop)), 0
            if h >= tgt and not fresh:
                return q, max(o, tgt), 1
        else:
            if h >= stop:
                return q, (stop if fresh else max(o, stop)), 0
            if l <= tgt and not fresh:
                return q, min(o, tgt), 1
    return 360, m[360, 0], 2


@njit(cache=True)
def simulate(m, b, atr, side_ok, sup, res, d0, d1, bounce, filt, buf, min_rr, cap, loss_stop, today):
    out = np.empty((40 * (d1 - d0) + 1, 10))
    n = 0
    for d in range(max(d0, 11), d1):
        taken = losses = 0
        free = 0                          # first minute with no open position
        for t in range(6, 67):            # bar t trades 09:45 .. 14:45
            if (cap and taken >= cap) or (loss_stop and losses >= 2):
                break
            S, R = sup[d, t - 1], res[d, t - 1]
            if np.isnan(S) or np.isnan(R):
                continue
            thr = b[d, t - 1, 3] / today  # one point at today's index level
            a = atr[d, t - 1]
            sd = 0
            if bounce:
                if t > 65 or free > (t + 1) * 5 or (filt and not side_ok[d, t]):
                    continue
                o, h, l, c = b[d, t]
                a = atr[d, t]
                mid = (h + l) / 2
                if l <= S + NEAR * a and c > S and c > o and c >= mid:
                    sd, stop, tgt = 1, min(l, S) - buf * a, R - NEAR * a
                elif h >= R - NEAR * a and c < R and c < o and c <= mid:
                    sd, stop, tgt = -1, max(h, R) + buf * a, S + NEAR * a
                if sd == 0:
                    continue
                j, at_open = (t + 1) * 5, True
                e = m[d, j, 0]
            else:
                if filt and not side_ok[d, t - 1]:
                    continue
                for j in range(max(t * 5, free), t * 5 + 5):
                    lo_hit, hi_hit = m[d, j, 2] <= S - thr, m[d, j, 1] >= R + thr
                    if lo_hit and hi_hit:
                        break
                    if lo_hit:
                        sd, e, stop, tgt = 1, min(S, m[d, j, 0]), S - buf * a, R - NEAR * a
                        break
                    if hi_hit:
                        sd, e, stop, tgt = -1, max(R, m[d, j, 0]), R + buf * a, S + NEAR * a
                        break
                if sd == 0:
                    continue
                at_open = False
            risk, gain = (e - stop) * sd, (tgt - e) * sd
            if risk <= 0 or gain <= 0 or gain < min_rr * risk:
                continue
            q, px, why = _exit(m[d], j, at_open, sd, stop, tgt)
            for z, v in enumerate((float(d), float(j), float(q), float(sd), e, px, float(why), risk, gain, 1.0 if at_open else 0.0)):
                out[n, z] = v
            n += 1
            taken += 1
            losses += (px - e) * sd <= 0
            free = q + 1
    return out[:n]


@njit(cache=True)
def randomise(m, tr, runs, seed, lo, hi):
    """Same days, stop and target distances; random minute and side. Gross return and reason per run."""
    np.random.seed(seed)
    ret, why = np.empty((runs, len(tr))), np.empty((runs, len(tr)))
    for r in range(runs):
        for i in range(len(tr)):
            d, sd = int(tr[i, 0]), 1 if np.random.random() < 0.5 else -1
            j = np.random.randint(lo, hi)
            e = m[d, j, 0]
            k = e / tr[i, 4]
            _, px, w = _exit(m[d], j, True, sd, e - sd * tr[i, 7] * k, e + sd * tr[i, 8] * k)
            ret[r, i], why[r, i] = (px - e) * sd / e, w
    return ret, why


COLS = ["day", "m_in", "m_out", "side", "entry", "exit", "why", "risk", "gain", "market"]
FEE_PCT = (0.05 + 0.002 + 2 * (0.00173 + 0.0001) * 1.18) / 100
FEE_RS = 2 * 20 * 1.18


def net_points(gross, why, market, today):
    """Gross return -> points at today's level after Dhan futures charges and 1 point per market fill."""
    slip = market + (why != 1)
    return gross * today - slip - FEE_PCT * today - FEE_RS / LOT


def table(raw, x, today):
    t = pd.DataFrame(raw, columns=COLS)
    t["gross"] = (t.exit - t.entry) * t.side / t.entry * today
    t["net"] = net_points(t.gross / today, t.why, t.market, today)
    t["date"] = x["days"][t.day.astype(int)]
    return t


def stats(p, dates) -> dict:
    p = np.asarray(p, float)
    if len(p) < 2:
        return {"trades": len(p)}
    daily = pd.Series(p, index=dates).groupby(level=0).sum()   # trades of one day are not independent
    eq = np.r_[0, p.cumsum()]
    run = worst = 0
    for v in p:
        run = run + 1 if v <= 0 else 0
        worst = max(worst, run)
    yr = daily.groupby(daily.index.year).sum()
    return {"trades": len(p), "win": round((p > 0).mean() * 100, 1), "avg": round(p.mean(), 2),
            "pf": round(p[p > 0].sum() / max(-p[p < 0].sum(), 1e-9), 2),
            "t": round(daily.sum() / math.sqrt((daily ** 2).sum()), 2), "total": round(p.sum()),
            "max_dd": round((eq - np.maximum.accumulate(eq)).min()), "losing_run": worst,
            "years_up": f"{(yr > 0).sum()}/{len(yr)}"}


PRESETS = {"plain": dict(level="prev", bounce=False, filt=False, buf=0.5, rr=0.0, cap=0),
           "careful": dict(level="range", bounce=True, filt=True, buf=0.5, rr=1.5, cap=3)}


def run(x, c, d0, d1, today, **over):
    c = {**c, **over}
    k = LEVELS.index(c["level"])
    raw = simulate(x["m"], x["b"], x["atr"], x["side"], x["sup"][k], x["res"][k], d0, d1, c["bounce"],
                   c["filt"], c["buf"], c["rr"], c["cap"], c.get("loss_stop", c["cap"] in (2, 3)), today)
    return table(raw, x, today)


def grid():
    x = features(bars())
    today = x["b"][-1, -1, 3]
    cut = int(x["days"].searchsorted(pd.Timestamp("2023-01-01")))
    print("days", len(x["days"]), "chosen on", cut, "today", today)
    rows = []
    combos = [dict(level=l, bounce=b, filt=f, buf=s, rr=r, cap=c) for l, b, f, s, r, c in itertools.product(
        LEVELS, (False, True), (False, True), (0.5, 1.0, 2.0), (0.0, 1.5), (1, 2, 3, 0))]
    for c in combos + list(PRESETS.values()):
        t = run(x, c, 0, cut, today)
        g, n, o = (stats(p, t.date) for p in (t.gross, t.net, t.gross - 6))
        rows.append({**c, **n, "gross_avg": g["avg"], "gross_pf": g["pf"], "gross_t": g["t"], "opt_t": o["t"]})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "range_grid_2017_2022.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(r.tail(2).T)
    r = r.iloc[:-2]
    print("net>0:", (r.avg > 0).sum(), "gross>0:", (r.gross_avg > 0).sum(), "of", len(r))
    ok = r[r.trades >= 200]
    print(ok.sort_values("t").tail(6), "\n", ok.sort_values("opt_t").tail(6))
    for k in ("level", "bounce", "filt", "buf", "rr", "cap"):
        print(r.groupby(k)[["trades", "win", "gross_avg", "avg", "pf"]].mean().round(2))
    keys = list(combos[0])
    best = {n: json.loads(ok.sort_values(s).iloc[-1][keys].to_json()) for n, s in (("best_fut", "t"), ("best_opt", "opt_t"))}
    (OUT / "range_finalists.json").write_text(json.dumps({**PRESETS, **best}, indent=1))
    print(best)


if __name__ == "__main__":
    if sys.argv[1] == "grid":
        grid()
    else:
        from .range_final import final
        final()
