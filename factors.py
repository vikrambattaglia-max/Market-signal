"""Stock factors that large systematic investors have made public (educational only).

Sources: Gu, Kelly & Xiu 2020 (Kelly works at AQR): momentum, liquidity and volatility
matter most; AQR: value, momentum, quality, low risk; BlackRock Systematic: fundamentals,
sentiment, macro. Their paid data (card spending, satellites, broker reports read by
language models) is not public and cannot be rebuilt here.

Every factor is a rank from 0 to 1 across all stocks on the same day, and uses only what
was known that day. Earnings count from the trading day after the report.
"""
import numpy as np
import pandas as pd

MOMENTUM = ["mom1", "mom6", "mom12", "chmom", "mom36", "maxret", "indmom"]
LIQUIDITY = ["dolvol", "illiq", "turn", "sdturn", "range"]
RISK = ["vol21", "idiovol", "beta"]
VALUE = ["ep", "dy", "mom60"]              # cheap on earnings, on dividends, after 5 weak years
QUALITY = ["egrow", "estab", "sue", "ear"]  # growing and steady profits, good surprises
PUBLIC_PRICE = MOMENTUM + LIQUIDITY + RISK
PUBLIC_ALL = PUBLIC_PRICE + VALUE + QUALITY


def price_factors(close, high, low, volume, spy, sector) -> dict:
    """close: adjusted prices (calendar x ticker). Returns raw values, not ranks."""
    r, m = close.pct_change(fill_method=None), spy.pct_change(fill_method=None)
    dv = (close * volume).replace(0, np.nan)
    f = {
        "mom1": close / close.shift(21) - 1,
        "mom6": close.shift(21) / close.shift(126) - 1,
        "mom12": close.shift(21) / close.shift(252) - 1,
        "mom36": close.shift(252) / close.shift(756) - 1,
        "mom60": -(close.shift(252) / close.shift(1260) - 1),
        "maxret": r.rolling(21, min_periods=15).max(),
        "dolvol": np.log(dv.rolling(42, min_periods=20).mean()),
        "illiq": (r.abs() / dv).rolling(252, min_periods=100).mean(),
        "turn": volume.rolling(21, min_periods=15).mean() / volume.rolling(252, min_periods=100).mean(),
        "sdturn": volume.rolling(63, min_periods=40).std() / volume.rolling(63, min_periods=40).mean(),
        "range": ((high - low) / close).rolling(21, min_periods=15).mean(),
        "vol21": r.rolling(21, min_periods=15).std(),
    }
    f["chmom"] = f["mom6"] - (close.shift(126) / close.shift(231) - 1)
    mv = m.rolling(252, min_periods=120).var()
    cov = (r.mul(m, axis=0)).rolling(252, min_periods=120).mean().sub(
        r.rolling(252, min_periods=120).mean().mul(m.rolling(252, min_periods=120).mean(), axis=0))
    f["beta"] = cov.div(mv, axis=0)
    tot = r.rolling(252, min_periods=120).var()
    f["idiovol"] = np.sqrt((tot - (f["beta"] ** 2).mul(mv, axis=0)).clip(lower=0))
    sec = pd.Series(sector).reindex(close.columns).fillna("other")
    f["indmom"] = f["mom6"].T.groupby(sec).transform("mean").T
    return f


def _known(s, cal, days=100):
    """Value on the calendar from the trading day after its date, for ~days trading days."""
    s = s.dropna()
    pos = cal.searchsorted(s.index, side="right")
    ok = pos < len(cal)
    out = pd.Series(np.nan, index=cal)
    out.iloc[pos[ok]] = s.values[ok]
    return out.ffill(limit=days)


def earnings_factors(price, spy, eps: dict, dividends) -> dict:
    """price: split-adjusted, NOT dividend-adjusted. eps: {ticker: frame(eps, surprise)}."""
    cal, cols = price.index, price.columns
    f = {k: pd.DataFrame(np.nan, index=cal, columns=cols) for k in ("ep", "egrow", "estab", "sue", "ear")}
    rel = price.div(spy, axis=0)
    for t, d in eps.items():
        if t not in cols or len(d) < 8:
            continue
        e = d["eps"]
        ttm = e.rolling(4).sum()
        p = price[t]
        f["ep"][t] = _known(ttm, cal) / p
        yoy = e - e.shift(4)
        scale = yoy.rolling(8, min_periods=6).std()
        f["egrow"][t] = _known(yoy / scale.replace(0, np.nan), cal)
        f["estab"][t] = -_known(e.rolling(12, min_periods=8).std() / e.abs().rolling(12, min_periods=8).mean(), cal)
        f["sue"][t] = _known(d["surprise"].clip(-50, 50), cal, 63)
        i = cal.searchsorted(d.index)
        i = np.unique(i[(i >= 1) & (i + 1 < len(cal))])
        react = pd.Series(rel[t].values[i + 1] / rel[t].values[i - 1] - 1, index=cal[i + 1])
        f["ear"][t] = _known(react, cal, 63)
    f["dy"] = dividends.reindex(index=cal, columns=cols).fillna(0).rolling(252, min_periods=200).sum() / price
    return f


def ranks(raw: dict) -> dict:
    return {k: v.replace([np.inf, -np.inf], np.nan).rank(axis=1, pct=True).astype("float32") for k, v in raw.items()}
