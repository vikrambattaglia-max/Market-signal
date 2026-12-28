"""Data layer: SPY prices and volume (yfinance) + macro series (FRED).

Educational project, not financial advice.
Everything here returns raw monthly data. The 1-month publication lag that
prevents look-ahead bias is applied in features.py, not here.
"""
import io
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
import yfinance as yf

log = logging.getLogger(__name__)

START = "2003-01-01"
FRED_SERIES = {
    "fedfunds": "FEDFUNDS",   # interest rates (monetary policy)
    "cpi": "CPIAUCSL",        # inflation
    "unrate": "UNRATE",       # unemployment
    "curve": "T10Y2Y",        # yield curve (10y minus 2y)
    "vix": "VIXCLS",          # fear / sentiment
    "baa": "BAA10Y",          # corporate credit spread: Moody's Baa minus 10y Treasury
}

_cache: dict = {}


def _cached(key, ttl, fn):
    """Tiny in-memory cache so repeated requests don't re-download."""
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    value = fn()
    _cache[key] = (time.time(), value)
    return value


def _retry(fn, tries=3, wait=2.0):
    """Free data sources fail sometimes: retry a few times before giving up."""
    for attempt in range(1, tries + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            log.warning("attempt %d/%d failed: %s", attempt, tries, exc)
            if attempt == tries:
                raise
            time.sleep(wait * attempt)


def fetch_fred(series_id: str) -> pd.Series:
    """One FRED series as a float Series.

    Uses the official FRED API when FRED_API_KEY is set (free key from
    https://fred.stlouisfed.org/docs/api/api_key.html). The keyless CSV download
    is only a fallback: FRED often refuses it from cloud servers (403).
    """
    key = os.environ.get("FRED_API_KEY")

    def go_api():
        r = requests.get(
            "https://api.stlouisfed.org/fred/series/observations",
            params={"series_id": series_id, "api_key": key, "file_type": "json",
                    "observation_start": START},
            timeout=30,
        )
        r.raise_for_status()
        obs = r.json()["observations"]
        s = pd.Series({pd.Timestamp(o["date"]): o["value"] for o in obs}, name=series_id)
        return pd.to_numeric(s.replace(".", float("nan")), errors="coerce")

    def go_csv():
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={START}"
        r = requests.get(url, timeout=20)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text), index_col=0, parse_dates=True, na_values=".")
        return df.iloc[:, 0].astype(float)

    return _retry(go_api if key else go_csv)


def fetch_prices(tickers, start: str = START, period: str | None = None) -> pd.DataFrame:
    """Daily adjusted OHLCV from yfinance. Use period="2y" for recent windows."""
    kwargs = {"auto_adjust": True, "progress": False}
    if period:
        kwargs["period"] = period
    else:
        kwargs["start"] = start

    def go():
        df = yf.download(tickers, **kwargs)
        if df is None or df.empty:
            raise ValueError("yfinance returned no data")
        return df

    return _retry(go)


def month_is_open(last_day, today=None) -> bool:
    """True while the month of the last price is still running (its return is not final)."""
    today = pd.Timestamp(today or pd.Timestamp.now("UTC").date())
    return (today.year, today.month) == (last_day.year, last_day.month)


def monthly_dataset(ttl: int = 3600) -> pd.DataFrame:
    """Monthly table: SPY close and volume + the macro series.

    Columns: close, volume, rv, fedfunds, cpi, unrate, curve, vix, baa.
    volume = average per day. rv = realised variance of SPY (mean squared daily % return x 21).
    df.attrs["partial"] tells whether the last row is a month still running.
    Index: month-end dates. Cached for `ttl` seconds.
    """

    def build():
        # all downloads at the same time: they are mostly waiting for the network
        with ThreadPoolExecutor(len(FRED_SERIES)) as pool:
            macro = {n: pool.submit(fetch_fred, sid) for n, sid in FRED_SERIES.items()}
            spy = fetch_prices("SPY")
            macro = {n: f.result() for n, f in macro.items()}
        close = spy["Close"].squeeze()
        volume = spy["Volume"].squeeze()

        cols = {
            "close": close.resample("ME").last(),
            # averages per day, so an unfinished month is comparable with the full ones
            "volume": volume.resample("ME").mean(),
            "rv": ((np.log(close).diff() * 100) ** 2).resample("ME").mean() * 21,
        }
        for name, s in macro.items():
            cols[name] = s.ffill().resample("ME").last()

        df = pd.DataFrame(cols)
        df = df.dropna(subset=["close"])        # keep months that have a price
        df = df.ffill()                         # macro releases arrive late
        df.attrs["as_of"] = close.dropna().index[-1].strftime("%Y-%m-%d")
        df.attrs["partial"] = month_is_open(close.dropna().index[-1])
        log.info("monthly dataset: %d rows, %s to %s", len(df),
                 df.index[0].date(), df.index[-1].date())
        return df

    return _cached("monthly", ttl, build)
