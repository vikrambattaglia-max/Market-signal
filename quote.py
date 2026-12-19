"""Live quote, key statistics and price history for one of the 12 stocks (via yfinance).

Prices from Yahoo are usually delayed by about 15 minutes during market hours.
"""
import logging
import math
import time

import pandas as pd
import yfinance as yf

log = logging.getLogger(__name__)

RANGES = {  # site label -> (yfinance period, interval)
    "1G": ("1d", "5m"),
    "5G": ("5d", "15m"),
    "1M": ("1mo", "60m"),
    "6M": ("6mo", "1d"),
    "YTD": ("ytd", "1d"),
    "1A": ("1y", "1d"),
    "5A": ("5y", "1wk"),
    "MAX": ("max", "1mo"),
}
_cache: dict = {}


def _cached(key, ttl, fn):
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    val = fn()
    _cache[key] = (time.time(), val)
    return val


def _num(v):
    try:
        v = float(v)
        return None if math.isnan(v) or math.isinf(v) else v
    except (TypeError, ValueError):
        return None


def _info(t: str) -> dict:
    """Slow, sometimes failing call: cached for an hour, never fatal."""
    def go():
        try:
            return yf.Ticker(t).info or {}
        except Exception:  # noqa: BLE001
            log.warning("info failed for %s", t)
            return {}
    return _cached(("info", t), 3600, go)


def _earnings(t: str):
    def go():
        try:
            cal = yf.Ticker(t).calendar
            d = cal.get("Earnings Date") if isinstance(cal, dict) else None
            if d:
                d = d[0] if isinstance(d, (list, tuple)) else d
                return pd.Timestamp(d).strftime("%Y-%m-%d")
        except Exception:  # noqa: BLE001
            pass
        return None
    return _cached(("earn", t), 6 * 3600, go)


def get_quote(t: str) -> dict:
    def go():
        fi = yf.Ticker(t).fast_info

        def g(k):
            try:
                return _num(getattr(fi, k))
            except Exception:  # noqa: BLE001  some fields fail for foreign or new listings
                return None

        def gs(k):
            try:
                return getattr(fi, k)
            except Exception:  # noqa: BLE001
                return None

        info = _info(t)
        i = lambda k: _num(info.get(k))  # noqa: E731
        price, prev = g("last_price") or i("regularMarketPrice"), g("previous_close") or i("regularMarketPreviousClose")
        div = i("dividendYield")
        if div is not None and div > 1:     # yfinance sometimes gives 0.45 meaning 0.45%
            div = div / 100
        return {
            "ticker": t,
            "name": info.get("longName") or info.get("shortName") or t,
            "exchange": info.get("fullExchangeName") or info.get("exchange") or gs("exchange"),
            "currency": info.get("currency") or gs("currency"),
            "market_state": info.get("marketState"),
            "price": price,
            "prev_close": prev,
            "change": (price - prev) if price and prev else None,
            "change_pct": (price / prev - 1) if price and prev else None,
            "pre_price": i("preMarketPrice"), "post_price": i("postMarketPrice"),
            "open": g("open") or i("regularMarketOpen"),
            "day_low": g("day_low") or i("dayLow"), "day_high": g("day_high") or i("dayHigh"),
            "year_low": g("year_low") or i("fiftyTwoWeekLow"), "year_high": g("year_high") or i("fiftyTwoWeekHigh"),
            "volume": g("last_volume") or i("volume"),
            "avg_volume": g("three_month_average_volume") or i("averageVolume"),
            "market_cap": g("market_cap") or i("marketCap"),
            "bid": i("bid"), "ask": i("ask"),
            "beta": i("beta"), "pe": i("trailingPE"), "forward_pe": i("forwardPE"),
            "eps": i("trailingEps"), "dividend_yield": div,
            "target": i("targetMeanPrice"), "recommendation": info.get("recommendationKey"),
            "ma50": g("fifty_day_average") or i("fiftyDayAverage"),
            "ma200": g("two_hundred_day_average") or i("twoHundredDayAverage"),
            "earnings_date": _earnings(t),
            "sector": info.get("sector"), "industry": info.get("industry"),
            "employees": info.get("fullTimeEmployees"), "website": info.get("website"),
            "summary": (info.get("longBusinessSummary") or "")[:900],
            "time": time.time(),
        }
    return _cached(("quote", t), 30, go)


def get_history(t: str, r: str) -> dict:
    period, interval = RANGES[r]

    def go():
        h = yf.Ticker(t).history(period=period, interval=interval, auto_adjust=False, prepost=False)
        if h is None or h.empty:
            raise ValueError("nessun dato storico")
        h = h.dropna(subset=["Close"])
        idx = h.index.tz_convert("Europe/Rome") if h.index.tz is not None else h.index
        intraday = interval.endswith("m")
        return {
            "range": r, "intraday": intraday,
            "t": [d.strftime("%Y-%m-%d %H:%M" if intraday else "%Y-%m-%d") for d in idx],
            "o": [round(float(x), 4) for x in h["Open"]], "h": [round(float(x), 4) for x in h["High"]],
            "l": [round(float(x), 4) for x in h["Low"]], "c": [round(float(x), 4) for x in h["Close"]],
            "v": [int(x) if x == x else 0 for x in h["Volume"]],
        }
    return _cached(("hist", t, r), 60 if r in ("1G", "5G") else 900, go)
