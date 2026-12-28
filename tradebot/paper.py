"""Paper trader for the Expiry-Eve Trend Spread. It only reads prices and writes a ledger.

    python -m tradebot.paper entry [--dry-run] [--force]   # about 15:00 IST, the session before expiry
    python -m tradebot.paper settle                        # after the expiry day's close
    python -m tradebot.paper show

Rules (backtest/option_selling.py, EVE): S = the at-the-money call + put. Sell one option S away
on the side the 75-minute UT Bot trend (key 3, ATR 10) is moving away from, buy the same type
2 x S further out, hold to settlement. Paper fills are pessimistic: sell at the bid, buy at the ask.
"""
from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path

import pandas as pd

from . import dhan_data as dhan
from .indicators import atr, session_bars, ut_bot_stop

LOT = 65
K_SHORT, K_WING = 1.0, 2.0
UT_KEY, UT_ATR = 3.0, 10
LEDGER = Path(os.environ.get("TRADEBOT_PAPER_LEDGER", "/mnt/project-files/paper-trading/ledger.jsonl"))
NSE_INDEX = "https://nsearchives.nseindia.com/content/indices/ind_close_all_{d:%d%m%Y}.csv"


def trend_75min(mins: pd.DataFrame, now: pd.Timestamp) -> tuple[int, pd.Timestamp, float]:
    """(+1 up / -1 down, close time of the last finished 75-minute candle, UT stop level)."""
    b = session_bars(mins, 75)
    b = b[b.index <= now]
    stop = ut_bot_stop(b["close"], atr(b, UT_ATR), UT_KEY)
    return (1 if b["close"].iloc[-1] > stop.iloc[-1] else -1), b.index[-1], float(stop.iloc[-1])


def nearest(strikes, target: float) -> float:
    ks = [k for k in strikes if k % 50 == 0]
    return min(ks, key=lambda x: (abs(x - target), x % 100))


def plan(chain: pd.DataFrame, trend: int) -> dict:
    """Strikes and paper fills from a live option chain."""
    q = chain[(chain.bid > 0) & (chain.ask > 0)].copy()
    q["mid"] = (q.bid + q.ask) / 2
    ce, pe = (q[q.type == t].set_index("strike") for t in ("CE", "PE"))
    both = [k for k in ce.index.intersection(pe.index) if k % 50 == 0]
    atm = min(both, key=lambda k: abs(ce.mid[k] - pe.mid[k]))
    s = float(ce.mid[atm] + pe.mid[atm])
    typ, side, sgn = ("PE", pe, -1) if trend > 0 else ("CE", ce, 1)
    k_short = nearest(side.index, atm + sgn * K_SHORT * s)
    k_long = nearest(side.index, k_short + sgn * K_WING * s)
    short, long_ = side.loc[k_short], side.loc[k_long]
    credit = float(short.bid - long_.ask)
    return {"atm": atm, "straddle": round(s, 2), "type": typ,
            "short_strike": k_short, "short_bid": float(short.bid), "short_ask": float(short.ask),
            "short_security_id": int(short.security_id),
            "long_strike": k_long, "long_bid": float(long_.bid), "long_ask": float(long_.ask),
            "long_security_id": int(long_.security_id),
            "credit": round(credit, 2), "credit_mid": round(float(short.mid - long_.mid), 2),
            "max_loss_rs": round((abs(k_long - k_short) - credit) * LOT)}


def charges(sell_px: float, buy_px: float, qty: int = LOT) -> float:
    """Dhan option charges for one sell and one buy order (Dec 2026 rates)."""
    def leg(px, buy):
        t = px * qty
        return (20 + t * (0.03553 + 0.0001) / 100) * 1.18 + t * (0.003 if buy else 0.15) / 100
    return leg(sell_px, False) + leg(buy_px, True)


def read_ledger(path: Path = LEDGER) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def write_ledger(rows: list[dict], path: Path = LEDGER) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def sessions_until(today: pd.Timestamp, expiry: pd.Timestamp) -> int:
    """Weekdays from today to expiry. Exchange holidays are not known here; use --force around them."""
    return len(pd.bdate_range(today.normalize().tz_localize(None), expiry)) - 1


def entry(dry_run: bool = False, force: bool = False, path: Path = LEDGER) -> dict:
    now = pd.Timestamp.now(dhan.IST)
    expiry = next(e for e in dhan.expiries() if e.date() > now.date())
    n = sessions_until(now, expiry)
    if n != 1 and not force:
        raise SystemExit(f"Next expiry {expiry:%d %b} is {n} weekdays away; entry is the session before expiry. Use --force to override.")
    rows = read_ledger(path)
    if any(r["expiry"] == f"{expiry:%Y-%m-%d}" for r in rows) and not dry_run:
        raise SystemExit(f"An entry for the {expiry:%d %b} expiry is already in the ledger.")
    trend, bar_close, stop = trend_75min(dhan.nifty_minutes(), now)
    spot, chain = dhan.option_chain(expiry)
    p = plan(chain, trend)
    rec = {"strategy": "expiry-eve trend spread", "paper": True, "lots": 1, "entry_time": now.isoformat(timespec="seconds"),
           "expiry": f"{expiry:%Y-%m-%d}", "nifty": spot, "trend": "up" if trend > 0 else "down",
           "trend_candle_close": bar_close.isoformat(timespec="minutes"), "ut_stop": round(stop, 2), **p, "status": "open"}
    if not dry_run:
        write_ledger(rows + [rec], path)
    return rec


def official_close(day: pd.Timestamp) -> float:
    req = urllib.request.Request(NSE_INDEX.format(d=day), headers={"User-Agent": "Mozilla/5.0"})
    d = pd.read_csv(urllib.request.urlopen(req, timeout=30))
    d.columns = [c.strip() for c in d.columns]
    return float(d.loc[d["Index Name"].str.strip().str.upper() == "NIFTY 50", "Closing Index Value"].iloc[0])


def settle_record(r: dict, settle: float) -> dict:
    sgn = 1 if r["type"] == "CE" else -1
    short_val = max(0.0, (settle - r["short_strike"]) * sgn)
    long_val = max(0.0, (settle - r["long_strike"]) * sgn)
    gross = (r["credit"] - short_val + long_val) * LOT * r["lots"]
    cost = charges(r["short_bid"], r["long_ask"]) * r["lots"] + long_val * LOT * r["lots"] * 0.15 / 100
    return {**r, "status": "settled", "settlement": settle, "gross_rs": round(gross), "charges_rs": round(cost),
            "net_rs": round(gross - cost)}


def settle(path: Path = LEDGER) -> list[dict]:
    """Settle open trades whose expiry day has closed, at NSE's official Nifty close.
    (From 7 Dec 2026 the exchange settles on a 3:00-3:30 PM average, which that close reflects.)"""
    now, rows, done = pd.Timestamp.now(dhan.IST), read_ledger(path), []
    for i, r in enumerate(rows):
        exp = pd.Timestamp(r["expiry"])
        if r["status"] == "open" and now.tz_localize(None) > exp + pd.Timedelta(hours=16):
            rows[i] = settle_record(r, official_close(exp))
            done.append(rows[i])
    if done:
        write_ledger(rows, path)
    return done


def describe(r: dict) -> str:
    out = (f"{r['expiry']} expiry | Nifty {r['nifty']:.0f}, trend {r['trend']} | S = {r['straddle']} (ATM {r['atm']:.0f})\n"
           f"  SELL {r['short_strike']:.0f} {r['type']} at {r['short_bid']} (bid)   BUY {r['long_strike']:.0f} {r['type']} at {r['long_ask']} (ask)\n"
           f"  credit {r['credit']} pts = Rs {r['credit'] * LOT:.0f} a lot (mid {r['credit_mid']}), max loss Rs {r['max_loss_rs']}")
    if r["status"] == "settled":
        out += f"\n  settled at {r['settlement']}: net Rs {r['net_rs']} after Rs {r['charges_rs']} charges"
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["entry", "settle", "show"])
    ap.add_argument("--dry-run", action="store_true", help="show the entry without writing it")
    ap.add_argument("--force", action="store_true", help="enter even if expiry is not the next weekday")
    a = ap.parse_args()
    if a.cmd == "entry":
        print(("DRY RUN, nothing saved\n" if a.dry_run else "PAPER ENTRY saved\n") + describe(entry(a.dry_run, a.force)))
    elif a.cmd == "settle":
        print("\n".join(describe(r) for r in settle()) or "Nothing to settle yet.")
    else:
        rows = read_ledger()
        print("\n".join(describe(r) for r in rows) or "Ledger is empty.")
        s = [r["net_rs"] for r in rows if r["status"] == "settled"]
        if s:
            print(f"{len(s)} settled, total net Rs {sum(s)}")


if __name__ == "__main__":
    main()
