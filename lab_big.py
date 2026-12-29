"""Do the public factors of the big firms beat the live stock model? Run by GitHub Actions.

Decided BEFORE looking at any result:
  - test stocks: always the same 89 of the site; 21 trading days ahead
  - choice on 2016-2023 only. A new model goes live only if there it has a better rank
    correlation than the live factors with t > 2, AND a positive top-minus-bottom in 2024+.
"""
import io
import json
import logging
import time

import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor

import factors as F
import stocks as S

logging.basicConfig(level=logging.WARNING, format="%(message)s")
H, START = 21, "2005-01-01"
SP500 = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"


def say(k, **kw):
    print("BIG", k, json.dumps(kw, default=str), flush=True)


class Net:
    """Three hidden layers (32-16-8), average of 5 seeds: the best model in Gu, Kelly & Xiu."""
    def fit(self, X, y):
        self.m = [MLPRegressor(hidden_layer_sizes=(32, 16, 8), alpha=1e-2, learning_rate_init=1e-3, batch_size=2048, max_iter=12,
                               early_stopping=True, n_iter_no_change=3, random_state=s).fit(X, y) for s in range(5)]
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.m], axis=0)


MODELS = {
    "ridge": lambda: Ridge(alpha=100.0),
    "trees": lambda: HistGradientBoostingRegressor(max_depth=3, learning_rate=0.03, max_iter=200,
                                                   min_samples_leaf=500, l2_regularization=5.0, random_state=0),
    "neural": Net,
}


def get_eps(names):
    import yfinance as yf
    out, last = {}, None
    for t in names:
        try:
            d = yf.Ticker(t).get_earnings_dates(limit=80)
            idx = d.index
            day = idx.tz_localize(None).normalize() + pd.to_timedelta((idx.hour >= 16).astype(int), unit="D")
            d = pd.DataFrame({"eps": d["Reported EPS"].values, "surprise": d["Surprise(%)"].values}, index=day)
            d = d[d["eps"].notna()].sort_index().astype(float)
            out[t] = d[~d.index.duplicated(keep="last")]
        except Exception as exc:  # noqa: BLE001
            last = f"{t}: {type(exc).__name__} {str(exc)[:100]}"
        time.sleep(0.1)
    say("eps", got=len(out), asked=len(names), first=str(min(d.index[0] for d in out.values() if len(d))) if out else None,
        median_reports=float(np.median([len(d) for d in out.values()])) if out else 0, last_error=last)
    return out


def build(extra=None):
    """extra(names, adj, spy, sector) can add more raw factors, turned into ranks like the others."""
    import yfinance as yf
    site = list(S.STOCKS) + S.TRAINING_UNIVERSE
    c = pd.read_csv(io.StringIO(requests.get(SP500, timeout=30).text))
    sector = dict(zip(c["Symbol"].str.replace(".", "-", regex=False), c["GICS Sector"]))
    sector.update({"RHM.DE": "Industrials", "SPCX": "Industrials", "ANT": "Information Technology", "TEM": "Health Care"})
    names = sorted(set(site) | set(sector))
    raw = yf.download(names + ["SPY"], start=START, auto_adjust=False, actions=True, progress=False)
    cal = raw["Close"]["SPY"].dropna().index
    px = {k: raw[k].reindex(cal).ffill(limit=3) for k in ("Close", "Adj Close", "High", "Low", "Volume")}
    div = raw["Dividends"].reindex(cal)
    names = [t for t in names if t in px["Close"] and px["Close"][t].notna().sum() > 60]
    adj, spy = px["Adj Close"][names], px["Adj Close"]["SPY"]
    k = adj / px["Close"][names]
    say("data", stocks=len(names), days=len(cal), last=str(cal[-1].date()))
    eps = get_eps(names)
    vol = px["Volume"][names]
    f = F.ranks({**F.price_factors(adj, px["High"][names] * k, px["Low"][names] * k, vol, spy, sector),
                 **F.earnings_factors(px["Close"][names], px["Close"]["SPY"], eps, div[names])})
    full = adj.copy()
    full["SPY"] = spy
    v = vol.copy()
    v["SPY"] = px["Volume"]["SPY"]
    f.update({f"now_{a}": b.astype("float32") for a, b in S.wide_features(full, v).items()})
    if extra:
        f.update(F.ranks(extra(names, adj, spy, sector)))
    fut = lambda h: (adj.shift(-h) / adj - 1).sub(spy.shift(-h) / spy - 1, axis=0)
    ex = fut(H)
    use = np.zeros(len(cal), bool)
    use[::5] = use[::H] = use[-1:] = True      # the last day is for today's signals (sfida.py)
    d = pd.DataFrame({a: b.loc[use, names].stack(future_stack=True) for a, b in f.items()})
    d["excess"] = ex.loc[use].stack(future_stack=True)
    d["excess5"] = fut(5).loc[use].stack(future_stack=True)
    d.index.names = ["date", "ticker"]
    d = d.reset_index()
    d = d[d["now_r21"].notna()]
    d["y"] = d.groupby("date")["excess"].rank(pct=True) - 0.5
    d["sector"] = d["ticker"].map(sector)
    cover = {a: round(float(d.loc[d["date"] >= "2012", a].notna().mean()), 2) for a in F.PUBLIC_ALL}
    say("coverage", **cover)
    return d, cal, site


def walk(d, cal, site, cols, factory, wide):
    pool = d if wide else d[d["ticker"].isin(site)]
    tr = pool[pool["date"].isin(cal[::5]) & pool["y"].notna() & (pool["date"] >= "2010")]
    te = d[d["ticker"].isin(site) & d["date"].isin(cal[::H]) & d["excess"].notna()]
    out = []
    for y in range(2016, cal[-1].year + 1):
        cut = cal[max(0, cal.searchsorted(pd.Timestamp(f"{y}-01-01")) - H - 5)]
        a, b = tr[tr["date"] <= cut], te[te["date"].dt.year == y]
        if b.empty:
            continue
        X = lambda q: q[cols].fillna(0.5).values - 0.5
        m = factory().fit(X(a), a["y"].values)
        out.append(b[["date", "ticker", "excess"]].assign(s=m.predict(X(b))))
    return pd.concat(out)


def report(r):
    ic, gap, hit = [], [], []
    for _, g in r.groupby("date"):
        if len(g) < 8:
            continue
        ic.append(g["s"].corr(g["excess"], method="spearman"))
        o, n = g.sort_values("s"), max(1, len(g) // 5)
        gap.append(o["excess"].tail(n).mean() - o["excess"].head(n).mean())
        up, win = g["s"] >= g["s"].median(), g["excess"] > g["excess"].median()
        hit.append((up == win).mean())
    ic, gap = np.array(ic), np.array(gap)
    t = lambda x: round(float(np.nanmean(x) / np.nanstd(x, ddof=1) * np.sqrt(len(x))), 2)
    return {"months": len(ic), "hit": round(float(np.mean(hit)), 4), "ic": round(float(np.nanmean(ic)), 4), "ic_t": t(ic),
            "gap_pct": round(float(gap.mean()) * 100, 2), "gap_t": t(gap)}


if __name__ == "__main__":
    d, cal, site = build()
    now = [c for c in d if c.startswith("now_")]
    sets = {"live": now, "public_price": F.PUBLIC_PRICE, "public_all": F.PUBLIC_ALL,
            "value+mom+quality": ["mom12", "vol21", "beta"] + F.VALUE + F.QUALITY}
    for wide in (False, True):
        for n, cols in sets.items():
            for m, fac in MODELS.items():
                r = walk(d, cal, site, cols, fac, wide)
                h = r["date"] >= "2024"
                say("result", train="500" if wide else "89", set=n, model=m, sel=report(r[~h]), hold=report(r[h]),
                    yours=report(r[h & r["ticker"].isin(S.STOCKS)]))
    te = d[d["ticker"].isin(site) & d["date"].isin(cal[::H]) & d["excess"].notna() & (d["date"] >= "2012")]
    for a in F.PUBLIC_ALL:                                  # each factor alone, no training
        q = te[te[a].notna()].assign(s=lambda x: x[a])
        say("alone", factor=a, y2012_2023=report(q[q["date"] < "2024"]), y2024=report(q[q["date"] >= "2024"]))
