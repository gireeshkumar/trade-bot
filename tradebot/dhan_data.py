"""Read-only Dhan Data API calls used by the paper trader. Places no orders.

Credentials come only from DHAN_CLIENT_ID / DHAN_ACCESS_TOKEN (the token lasts about 24 hours).
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

import pandas as pd

BASE = "https://api.dhan.co/v2"
NIFTY = {"UnderlyingScrip": 13, "UnderlyingSeg": "IDX_I"}
IST = "Asia/Kolkata"
_last_chain = 0.0


class DhanError(RuntimeError):
    pass


def _call(path: str, body: dict | None = None) -> dict:
    try:
        headers = {"access-token": os.environ["DHAN_ACCESS_TOKEN"], "client-id": os.environ["DHAN_CLIENT_ID"],
                   "Content-Type": "application/json", "Accept": "application/json"}
    except KeyError as e:
        raise DhanError(f"{e.args[0]} is not set") from None
    req = urllib.request.Request(BASE + path, data=None if body is None else json.dumps(body).encode(),
                                 headers=headers, method="GET" if body is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise DhanError(f"{path}: HTTP {e.code} {e.read().decode()[:300]}") from None


def token_valid_until() -> str:
    return _call("/profile").get("tokenValidity", "")


def expiries() -> list[pd.Timestamp]:
    return [pd.Timestamp(x) for x in _call("/optionchain/expirylist", NIFTY)["data"]]


def option_chain(expiry: pd.Timestamp) -> tuple[float, pd.DataFrame]:
    """(Nifty last price, one row per strike and type with bid, ask, last, security_id)."""
    global _last_chain
    time.sleep(max(0.0, 3.1 - (time.time() - _last_chain)))  # Dhan allows one chain call per 3 seconds
    d = _call("/optionchain", {**NIFTY, "Expiry": f"{expiry:%Y-%m-%d}"})["data"]
    _last_chain = time.time()
    rows = []
    for k, v in d["oc"].items():
        for typ, key in (("CE", "ce"), ("PE", "pe")):
            q = v.get(key)
            if q:
                rows.append({"strike": float(k), "type": typ, "bid": q["top_bid_price"], "ask": q["top_ask_price"],
                             "last": q["last_price"], "volume": q["volume"], "oi": q["oi"],
                             "iv": q.get("implied_volatility"), "security_id": q["security_id"]})
    return float(d["last_price"]), pd.DataFrame(rows)


def nifty_minutes(days: int = 85) -> pd.DataFrame:
    """Nifty 50 1-minute candles, index = bar start in IST. Dhan serves up to 90 days a call."""
    now = pd.Timestamp.now(IST)
    h = _call("/charts/intraday", {"securityId": "13", "exchangeSegment": "IDX_I", "instrument": "INDEX", "interval": "1",
                                   "fromDate": f"{now - pd.Timedelta(days=days):%Y-%m-%d} 09:15:00",
                                   "toDate": f"{now:%Y-%m-%d %H:%M:%S}"})
    idx = pd.to_datetime(h["timestamp"], unit="s", utc=True).tz_convert(IST)
    return pd.DataFrame({k: h[k] for k in ("open", "high", "low", "close")}, index=idx)
