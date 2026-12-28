"""Minute-by-minute prices of expired Nifty and Sensex weekly options, from Dhan's Data API.

    python -m backtest.dhan_options atm     # at-the-money calls and puts for every session (finds the expiry days)
    python -m backtest.dhan_options daily   # official index closes, used for settlement
    python -m backtest.dhan_options chain   # up to 10 strikes out of the money, for expiry days and the day before

Read-only (POST /v2/charts/rollingoption). Needs DHAN_CLIENT_ID and a valid DHAN_ACCESS_TOKEN.
Saved under data/dhan/, which git ignores: the repository is public and the data is Dhan's.

What Dhan returns is a ROLLING series: "ATM+3" is whichever strike is 3 steps above the index in
that minute, so one series hops between contracts. Each row carries its real strike, and
load_chain() regroups the rows into fixed contracts. A contract therefore has prices only in
minutes when it was within 10 strikes of the index.

Undocumented limits found by trying: every parameter except the dates must be a string, a call may span at
most two calendar days (fromDate and toDate both inclusive), and nothing exists beyond ATM+/-10.
"""
from __future__ import annotations

import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import pandas as pd

from tradebot.dhan_data import DhanError, _call
from .data import DATA_DIR, IST, RAW_DIR, load_1min

DHAN_DIR = DATA_DIR / "dhan"
FIRST_DAY = "2021-12-29"   # Dhan keeps five years
RATE = 4.3                 # calls per second; Dhan allows 5 and refuses bursts
FIELDS = ["open", "high", "low", "close", "iv", "volume", "oi", "spot", "strike"]


@dataclass(frozen=True)
class Underlying:
    name: str
    segment: str
    security_id: str
    step: int
    start: str


UNDERLYINGS = {"NIFTY": Underlying("NIFTY", "NSE_FNO", "13", 50, FIRST_DAY),
               "SENSEX": Underlying("SENSEX", "BSE_FNO", "51", 100, "2023-05-15")}  # weekly options relaunched May 2023

_lock = threading.Lock()
_next = 0.0


def _throttle() -> None:
    global _next
    with _lock:
        wait = max(0.0, _next - time.time())
        _next = max(_next, time.time()) + 1 / RATE
    time.sleep(wait)


def _pause(seconds: float) -> None:
    """Hold back every worker, not just the one that was refused."""
    global _next
    with _lock:
        _next = max(_next, time.time() + seconds)


def fetch(u: Underlying, typ: str, offset: int, d0: str, d1: str, flag: str = "WEEK", code: int = 1) -> pd.DataFrame:
    strike = "ATM" if offset == 0 else f"ATM{offset:+d}"
    body = {"exchangeSegment": u.segment, "interval": "1", "securityId": u.security_id, "instrument": "OPTIDX",
            "expiryFlag": flag, "expiryCode": str(code), "strike": strike,
            "drvOptionType": "CALL" if typ == "CE" else "PUT", "requiredData": FIELDS, "fromDate": d0, "toDate": d1}
    for attempt in range(12):
        _throttle()
        try:
            r = _call("/charts/rollingoption", body)
            break
        except DhanError as e:
            if "HTTP 401" in str(e) or "HTTP 400" in str(e) or attempt == 11:
                raise
            if "HTTP 429" in str(e):
                _pause(5.0)
        except OSError:
            if attempt == 11:
                raise
        time.sleep(min(2 ** attempt, 30))
    x = (r.get("data") or {}).get(typ.lower()) or {}
    if not x.get("timestamp"):
        return pd.DataFrame()
    f = pd.DataFrame({k: x[k] for k in FIELDS if x.get(k)})
    f.insert(0, "time", pd.DatetimeIndex(pd.to_datetime(x["timestamp"], unit="s", utc=True)).tz_convert(IST).tz_localize(None))
    return f.assign(type=typ, offset=offset)


def sessions() -> list[pd.Timestamp]:
    """Trading days with a full session in the public Nifty minute history."""
    t = load_1min(RAW_DIR).index.tz_localize(None)
    n = pd.Series(1, index=t.normalize()).groupby(level=0).size()
    return list(n[(n > 300) & (n.index >= FIRST_DAY)].index)


def spans(days: list[pd.Timestamp]) -> list[list[pd.Timestamp]]:
    """Pair up sessions on consecutive calendar days, so that one call covers two."""
    out, i = [], 0
    while i < len(days):
        two = i + 1 < len(days) and (days[i + 1] - days[i]).days == 1
        out.append(days[i:i + 2] if two else days[i:i + 1])
        i += 2 if two else 1
    return out


def run(jobs: list[tuple]) -> None:
    """jobs: (file, underlying, days, [(type, offset)]). A file is written only when it is complete."""
    t0, done, total = time.time(), 0, len(jobs)

    def one(job):
        f, u, days, series = job
        if f.exists():
            return
        parts = [fetch(u, t, k, f"{days[0]:%Y-%m-%d}", f"{days[-1]:%Y-%m-%d}") for t, k in series]
        parts = [p for p in parts if len(p)]
        d = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        tmp = f.with_suffix(".tmp")
        d.to_parquet(tmp)
        tmp.rename(f)

    with ThreadPoolExecutor(8) as ex:
        for _ in ex.map(one, jobs):
            done += 1
            if done % 50 == 0:
                print(f"{done}/{total} files, {time.time() - t0:.0f}s", flush=True)


def fetch_atm() -> None:
    jobs = []
    for u in UNDERLYINGS.values():
        out = DHAN_DIR / u.name / "atm"
        out.mkdir(parents=True, exist_ok=True)
        for s in spans([d for d in sessions() if d >= pd.Timestamp(u.start)]):
            jobs.append((out / f"{s[0]:%Y%m%d}.parquet", u, s, [("CE", 0), ("PE", 0)]))
    run(jobs)


def load_atm(name: str) -> pd.DataFrame:
    fs = sorted((DHAN_DIR / name / "atm").glob("*.parquet"))
    return pd.concat([d for d in map(pd.read_parquet, fs) if len(d)], ignore_index=True)


def fetch_daily_close() -> None:
    """Official daily closes of both indices from Dhan (BSE's own files are not reachable here)."""
    for u in UNDERLYINGS.values():
        r = _call("/charts/historical", {"securityId": u.security_id, "exchangeSegment": "IDX_I", "instrument": "INDEX",
                                         "expiryCode": 0, "oi": False, "fromDate": FIRST_DAY,
                                         "toDate": f"{pd.Timestamp.now() + pd.Timedelta(days=1):%Y-%m-%d}"})
        t = pd.DatetimeIndex(pd.to_datetime(r["timestamp"], unit="s", utc=True)).tz_convert(IST).tz_localize(None).normalize()
        pd.DataFrame({"close": r["close"]}, index=t).to_parquet(DHAN_DIR / u.name / "daily.parquet")


def find_expiries(name: str) -> list[pd.Timestamp]:
    """Days on which the nearest at-the-money options lost all their time value by the close.

    Checked for Nifty against the expiry dates in NSE's daily files (see minute_report).
    """
    a = load_atm(name)
    a["day"] = a.time.dt.normalize()
    out = []
    for d, g in a.groupby("day"):
        last = 15 * 60 + 28  # both markets closed at 15:30 until 3 August 2026, then 15:40
        g = g[(g.time.dt.hour * 60 + g.time.dt.minute) <= last]
        w = g.pivot_table(index=["time", "strike", "spot"], columns="type", values="close").dropna()
        if w.empty:
            continue
        r = w.reset_index().iloc[-1]
        # The cheaper of the pair is all time value: under 0.1% of the index only at expiry (Nifty: 0.087% at most, 0.112% at least the day before).
        if min(r.CE, r.PE) / r.spot < 0.0010:
            out.append(d)
    return out


def chain_file(name: str, day: pd.Timestamp):
    return DHAN_DIR / name / "chain" / f"{day:%Y%m%d}.parquet"


def fetch_chain() -> None:
    """All strikes the strategy can touch, calls and puts, on every expiry day and the session before it (newest first)."""
    days, jobs = sessions(), []
    pos = {d: i for i, d in enumerate(days)}
    # Out-of-the-money strikes to the limit, in-the-money ones to 4 steps: a spread sold out of the
    # money needs deeper ones only after its loss is already near the maximum (valued at intrinsic).
    series = [("CE", k) for k in range(-4, 11)] + [("PE", k) for k in range(-10, 5)]
    for u in UNDERLYINGS.values():
        (DHAN_DIR / u.name / "chain").mkdir(parents=True, exist_ok=True)
        for e in reversed(find_expiries(u.name)):
            if e in pos and pos[e] > 0:
                for s in spans([days[pos[e] - 1], e]):
                    jobs.append((chain_file(u.name, s[0]), u, s, series))
    print(len(jobs), "files,", len(jobs) * len(series), "calls", flush=True)
    run(jobs)


def load_chain(name: str, eve: pd.Timestamp, expiry: pd.Timestamp) -> pd.DataFrame:
    """All rows for the two days, one per minute, type and real strike."""
    parts = [pd.read_parquet(f) for f in (chain_file(name, eve), chain_file(name, expiry)) if f.exists()]
    parts = [p for p in parts if len(p)]
    if not parts:
        return pd.DataFrame()
    d = pd.concat(parts, ignore_index=True)
    day = d.time.dt.normalize()
    return d[day.isin([eve, expiry])].drop_duplicates(["time", "type", "strike"]).sort_values("time", ignore_index=True)


if __name__ == "__main__":
    {"atm": fetch_atm, "chain": fetch_chain, "daily": fetch_daily_close}[sys.argv[1]]()
