"""Company data known on each past day (educational, not financial advice).

  sue  earnings surprise of the last report (%), valid for 90 days after it
  ear  how the stock moved versus SPY around that report (3 days), valid for 90 days
  roa  yearly net income / total assets, from the date the report was FILED with the SEC
  ag   yearly growth of total assets (companies that expand fast have tended to do worse)

Every value appears only from the trading day AFTER it became public: no look-ahead.
"""
import logging
import time

import numpy as np
import pandas as pd
import requests

log = logging.getLogger(__name__)
SEC = {"User-Agent": "Market-Signal educational project github.com/vikrambattaglia-max/Market-signal"}
VALID_DAYS = 90


def earnings(tickers) -> dict:
    """{ticker: Series(surprise %, index = announcement day)} from Yahoo."""
    import yfinance as yf
    out, last = {}, None
    for t in tickers:
        try:
            d = yf.Ticker(t).get_earnings_dates(limit=70)
            s = d["Surprise(%)"].dropna()
            idx = s.index
            # after the close (16:00) the news belongs to the next day
            days = idx.tz_localize(None).normalize() + pd.to_timedelta((idx.hour >= 16).astype(int), unit="D")
            s = pd.Series(s.values, index=days).sort_index()
            out[t] = s[~s.index.duplicated(keep="last")].astype(float)
        except Exception as exc:  # noqa: BLE001
            last = f"{t}: {type(exc).__name__} {str(exc)[:120]}"
        time.sleep(0.2)
    log.warning("earnings: %d/%d tickers, last error: %s", len(out), len(tickers), last)
    return out


def _concept(cik: int, name: str) -> pd.DataFrame:
    r = requests.get(f"https://data.sec.gov/api/xbrl/companyconcept/CIK{cik:010d}/us-gaap/{name}.json",
                     headers=SEC, timeout=20)
    r.raise_for_status()
    d = pd.DataFrame(r.json()["units"]["USD"])
    d = d[d["form"].isin(["10-K", "10-K/A"])].copy()
    d["end"], d["filed"] = pd.to_datetime(d["end"]), pd.to_datetime(d["filed"])
    if "start" in d:
        days = (d["end"] - pd.to_datetime(d["start"])).dt.days
        d = d[days.between(340, 380)]
    # the FIRST value filed for each year: later corrections were not known then
    return d.sort_values("filed").drop_duplicates("end").set_index("end")[["val", "filed"]].sort_index()


def fundamentals(tickers) -> dict:
    """{ticker: DataFrame(roa, ag, index = filing day)} from the SEC."""
    out, last = {}, None
    try:
        r = requests.get("https://www.sec.gov/files/company_tickers.json", headers=SEC, timeout=20)
        r.raise_for_status()
        cik = {v["ticker"]: v["cik_str"] for v in r.json().values()}
    except Exception as exc:  # noqa: BLE001
        log.warning("fundamentals: SEC not reachable: %s", exc)
        return out
    for t in tickers:
        if t not in cik:
            continue
        try:
            ni, at = _concept(cik[t], "NetIncomeLoss"), _concept(cik[t], "Assets")
            d = at.join(ni, how="inner", lsuffix="_a", rsuffix="_n")
            res = pd.DataFrame({"roa": d["val_n"] / d["val_a"], "ag": d["val_a"].pct_change(fill_method=None)})
            res.index = pd.DatetimeIndex(d[["filed_a", "filed_n"]].max(axis=1))
            res = res.sort_index()
            out[t] = res[~res.index.duplicated(keep="last")]
        except Exception as exc:  # noqa: BLE001
            last = f"{t}: {type(exc).__name__} {str(exc)[:120]}"
        time.sleep(0.25)
    log.warning("fundamentals: %d/%d tickers, last error: %s", len(out), len(tickers), last)
    return out


def _spread(events: pd.Series, cal: pd.DatetimeIndex, valid_days: int) -> pd.Series:
    """Put each value on the calendar from the trading day AFTER its date, for valid_days."""
    events = events.dropna()
    pos = cal.searchsorted(events.index, side="right")
    ok = pos < len(cal)
    pos, vals = pos[ok], events.values[ok]
    s = pd.Series(np.nan, index=cal)
    s.iloc[pos] = vals
    return s.ffill(limit=int(valid_days * 252 / 365))


def wide(close: pd.DataFrame, earn: dict, fund: dict) -> dict:
    """{feature: frame of ranks 0-1}, same shape as the price features in stocks.py."""
    cal = close["SPY"].dropna().index
    px = close.reindex(cal).ffill(limit=3)
    cols = [c for c in px.columns if c != "SPY"]
    rel = px.div(px["SPY"], axis=0)
    raw = {k: pd.DataFrame(np.nan, index=cal, columns=cols) for k in ("sue", "ear", "roa", "ag")}
    for t, s in earn.items():
        if t not in raw["sue"]:
            continue
        raw["sue"][t] = _spread(s.clip(-50, 50), cal, VALID_DAYS)
        # reaction: from the close before the report to the close of the day after it
        i = cal.searchsorted(s.index)
        i = i[(i >= 1) & (i + 1 < len(cal))]
        react = rel[t].values[i + 1] / rel[t].values[i - 1] - 1
        raw["ear"][t] = _spread(pd.Series(react, index=cal[i + 1]).groupby(level=0).last(), cal, VALID_DAYS)
    for t, d in fund.items():
        for k in ("roa", "ag"):
            if t in raw[k]:
                raw[k][t] = _spread(d[k], cal, 460)
    return {k: v.rank(axis=1, pct=True) for k, v in raw.items()}
