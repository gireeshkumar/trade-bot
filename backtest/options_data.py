"""Real NIFTY option prices from NSE's daily F&O bhavcopies (official end-of-day files).

    python -m backtest.options_data      # fetch 2019-02 to today into data/nse_fo/, build one parquet

Per day it keeps every NIFTY option and future (open, high, low, close, settlement,
open interest, contracts) plus NSE's official Nifty 50 and India VIX open/high/low/close.
GET requests to nsearchives.nseindia.com only.
"""
from __future__ import annotations

import io
import sys
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FO_DIR = DATA_DIR / "nse_fo"
OPTIONS = DATA_DIR / "nifty_options.parquet"
INDEX = DATA_DIR / "nifty_vix_daily.parquet"
BASE = "https://nsearchives.nseindia.com/content"
UDIFF_FROM = pd.Timestamp("2024-07-08")  # NSE changed the file format on this day
COLS = ["date", "expiry", "strike", "type", "open", "high", "low", "close", "settle", "oi", "contracts"]


def _get(url: str) -> bytes | None:
    """Body, or None when NSE has no file for that day (holiday)."""
    err = None
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=40) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            err = e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            err = e
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"{url}: {err}")


def fo_url(d: pd.Timestamp) -> str:
    if d >= UDIFF_FROM:
        return f"{BASE}/fo/BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
    m = d.strftime("%b").upper()
    return f"{BASE}/historical/DERIVATIVES/{d:%Y}/{m}/fo{d:%d}{m}{d:%Y}bhav.csv.zip"


def parse_fo(raw: bytes, d: pd.Timestamp, symbol: str = "NIFTY") -> pd.DataFrame:
    z = zipfile.ZipFile(io.BytesIO(raw))
    f = pd.read_csv(z.open(z.namelist()[0]), low_memory=False)
    f.columns = [c.strip() for c in f.columns]
    if "TckrSymb" in f.columns:
        f = f[(f.TckrSymb == symbol) & f.FinInstrmTp.isin(["IDO", "IDF"])]
        out = pd.DataFrame({
            "expiry": pd.to_datetime(f.XpryDt), "strike": f.StrkPric.fillna(0), "type": f.OptnTp.fillna("XX"),
            "open": f.OpnPric, "high": f.HghPric, "low": f.LwPric, "close": f.ClsPric, "settle": f.SttlmPric,
            "oi": f.OpnIntrst, "contracts": f.TtlTradgVol})
    else:
        f = f[(f.SYMBOL.str.strip() == symbol) & f.INSTRUMENT.str.strip().isin(["OPTIDX", "FUTIDX"])]
        out = pd.DataFrame({
            "expiry": pd.to_datetime(f.EXPIRY_DT, format="%d-%b-%Y"), "strike": f.STRIKE_PR, "type": f.OPTION_TYP,
            "open": f.OPEN, "high": f.HIGH, "low": f.LOW, "close": f.CLOSE, "settle": f.SETTLE_PR,
            "oi": f.OPEN_INT, "contracts": f.CONTRACTS})
    out["strike"] = out["strike"].astype(float)
    out.insert(0, "date", d)
    return out[COLS]


def fetch_day(d: pd.Timestamp) -> str:
    f_opt, f_idx = FO_DIR / f"{d:%Y%m%d}.parquet", FO_DIR / f"{d:%Y%m%d}.idx.csv"
    if f_opt.exists() and f_idx.exists():
        return "cached"
    raw = _get(fo_url(d))
    if raw is None:
        return "none"
    idx = _get(f"{BASE}/indices/ind_close_all_{d:%d%m%Y}.csv")
    if idx is None:
        return "no-index"
    parse_fo(raw, d).to_parquet(f_opt)
    f_idx.write_bytes(idx)
    return "ok"


# Other NSE indices that had weekly options until November 2024: a test set that played
# no part in choosing any Nifty rule. {symbol: (name in NSE's index file, first weekly expiries)}
OTHERS = {"BANKNIFTY": ("NIFTY BANK", "2016-06-01"),
          "FINNIFTY": ("NIFTY FINANCIAL SERVICES", "2021-02-01"),
          "MIDCPNIFTY": ("NIFTY MIDCAP SELECT", "2022-02-01")}
OTHERS_END = pd.Timestamp("2024-11-30")
OTHER_DIR = DATA_DIR / "nse_fo_other"


def fetch_day_others(d: pd.Timestamp) -> str:
    done = OTHER_DIR / f"{d:%Y%m%d}.parquet"
    if done.exists():
        return "cached"
    raw = _get(fo_url(d))
    idx = _get(f"{BASE}/indices/ind_close_all_{d:%d%m%Y}.csv") if raw else None
    if raw is None or idx is None:
        return "none"
    i = pd.read_csv(io.BytesIO(idx))
    i.columns = [c.strip() for c in i.columns]
    spot = pd.to_numeric(i.set_index(i["Index Name"].str.strip().str.upper())["Closing Index Value"], errors="coerce")
    out = []
    for sym, (name, start) in OTHERS.items():
        if d < pd.Timestamp(start):
            continue
        p = parse_fo(raw, d, sym)
        p = p[(p.type != "XX") & ((p.expiry - d).dt.days <= 45) & (p.contracts > 0)]
        out.append(p.assign(symbol=sym, spot=spot.get(name, float("nan"))))
    pd.concat(out, ignore_index=True).to_parquet(done)
    return "ok"


def fetch_others(start: str = "2016-06-01", end: str | None = None) -> None:
    OTHER_DIR.mkdir(parents=True, exist_ok=True)
    days = pd.bdate_range(start, end or OTHERS_END)
    with ThreadPoolExecutor(5) as ex:
        print(pd.Series(list(ex.map(fetch_day_others, days))).value_counts().to_dict())


def _index_row(f: Path) -> dict:
    d = pd.read_csv(f)
    d.columns = [c.strip() for c in d.columns]
    d = d.set_index(d["Index Name"].str.strip().str.upper())
    row = {"date": pd.Timestamp(f.name[:8])}
    for name, p in [("NIFTY 50", "nifty"), ("INDIA VIX", "vix")]:
        for col, k in [("Open Index Value", "open"), ("High Index Value", "high"),
                       ("Low Index Value", "low"), ("Closing Index Value", "close")]:
            row[f"{p}_{k}"] = pd.to_numeric(d.loc[name, col], errors="coerce") if name in d.index else float("nan")
    return row


def build() -> None:
    files = sorted(FO_DIR.glob("*.parquet"))
    pd.concat([pd.read_parquet(f) for f in files], ignore_index=True).to_parquet(OPTIONS)
    pd.DataFrame([_index_row(f) for f in sorted(FO_DIR.glob("*.idx.csv"))]).set_index("date").to_parquet(INDEX)


def main(start: str = "2019-02-01") -> None:
    FO_DIR.mkdir(parents=True, exist_ok=True)
    days = pd.date_range(start, pd.Timestamp.now().normalize())
    with ThreadPoolExecutor(6) as ex:
        res = pd.Series(list(ex.map(fetch_day, days)), index=days)
    print(res.value_counts().to_string())
    print("missing index file:", [f"{d:%Y-%m-%d}" for d in res.index[res == "no-index"]])
    build()


if __name__ == "__main__":
    main(*sys.argv[1:])
