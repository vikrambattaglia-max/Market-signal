"""Report card for each stock of the site against the S&P 500 (educational only).

It DESCRIBES a stock today, it does not predict: in our tests these factors did not beat
chance (see lab_big.py). GitHub Actions runs this every weekday evening and stores
scorecard.json in the "data" branch; the site only reads that file.

Grades 1-10 are tenths of the ranking among all stocks with data (10 = top 10%):
  value      last 12 months of earnings over price (10 = cheapest)
  momentum   price trend of the last 6 and 12 months, last month left out
  quality    stable and growing earnings per share
  calm       low volatility of its own and low beta (10 = calmest)
"""
import json
import sys

import numpy as np
import pandas as pd

import factors as F
import stocks as S

START = "2022-06-01"


def grade(rank: pd.Series) -> pd.Series:
    """Rank the combined score again, so 10 really means the top 10%."""
    p = rank.dropna().rank(pct=True)
    return np.ceil(p * 10).clip(1, 10).astype(int), p


def build(close, adj, high, low, volume, div, eps, sector) -> dict:
    names = [c for c in close.columns if c != "SPY"]
    spy = adj["SPY"]
    raw = {**F.price_factors(adj[names], high[names], low[names], volume[names], spy, sector),
           **F.earnings_factors(close[names], close["SPY"], eps, div[names])}
    last = {k: v.replace([np.inf, -np.inf], np.nan).iloc[-1] for k, v in raw.items()}
    r = {k: v.rank(pct=True) for k, v in last.items()}
    both = lambda a, b: (a + b) / 2                       # missing if either is missing
    parts = {"value": r["ep"], "momentum": both(r["mom6"], r["mom12"]),
             "quality": both(r["estab"], r["egrow"]), "calm": both(1 - r["idiovol"], 1 - r["beta"])}
    graded = {k: grade(v) for k, v in parts.items()}
    num = lambda v, n=3: None if v is None or not np.isfinite(v) else round(float(v), n)
    out = {}
    for t in S.STOCKS:
        if t not in names:
            continue
        e = eps.get(t)
        card = {k: ({"grade": int(g[t]), "better_than": int(round(float(p[t]) * 100))} if t in g.index else None)
                for k, (g, p) in graded.items()}
        ep = last["ep"].get(t, np.nan)
        facts = {"pe": num(1 / ep, 1) if ep > 0 else None, "loss": bool(ep < 0), "dividend": num(last["dy"].get(t, np.nan), 4),
                 "ret12": num(last["mom12"].get(t, np.nan)), "beta": num(last["beta"].get(t, np.nan), 2),
                 "beats": None, "reports": None, "eps_growth": None}
        if e is not None and len(e):
            s = e["surprise"].dropna().tail(8)
            facts["beats"], facts["reports"] = int((s > 0).sum()), int(len(s))
            if len(e) >= 8 and e["eps"].iloc[-8:-4].sum() > 0:
                facts["eps_growth"] = num(e["eps"].iloc[-4:].sum() / e["eps"].iloc[-8:-4].sum() - 1)
        out[t] = {"grades": card, "facts": facts}
    return {"as_of": close.index[-1].strftime("%Y-%m-%d"), "universe": len(names), "stocks": out}


def main(path):
    import io

    import requests
    import yfinance as yf
    from lab_big import SP500, get_eps
    c = pd.read_csv(io.StringIO(requests.get(SP500, timeout=30).text))
    sector = dict(zip(c["Symbol"].str.replace(".", "-", regex=False), c["GICS Sector"]))
    names = sorted(set(sector) | set(S.STOCKS))
    raw = yf.download(names + ["SPY"], start=START, auto_adjust=False, actions=True, progress=False)
    cal = raw["Close"]["SPY"].dropna().index
    px = {k: raw[k].reindex(cal).ffill(limit=5) for k in ("Close", "Adj Close", "High", "Low", "Volume")}
    keep = [t for t in names if t in px["Close"] and np.isfinite(px["Close"][t].iloc[-1])] + ["SPY"]
    if len(keep) < 400:
        sys.exit(f"only {len(keep)} stocks: keeping yesterday's file")
    eps = get_eps(keep[:-1])
    if len(eps) < 350:
        sys.exit(f"only {len(eps)} earnings histories: keeping yesterday's file")
    q = {k: v[keep] for k, v in px.items()}
    k = q["Adj Close"] / q["Close"]
    res = build(q["Close"], q["Adj Close"], q["High"] * k, q["Low"] * k, q["Volume"],
                raw["Dividends"].reindex(cal)[keep], eps, sector)
    with open(path, "w") as f:
        json.dump(res, f, allow_nan=False)
    print(json.dumps(res))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "scorecard.json")
