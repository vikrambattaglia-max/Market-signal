"""One-off experiments on real data, run by GitHub Actions (python lab.py), never by the live site.

Choices look ONLY at the selection years (up to 2023). 2024+ is printed as a check.
"""
import gc
import json
import logging

import numpy as np
import pandas as pd

log = logging.getLogger("lab")


def say(kind, **kw):
    log.warning("LAB %s %s", kind, json.dumps(kw, default=str))


class FastLogit:
    """Same maths as scikit-learn's median fill + scaling + LogisticRegression(C),
    solved with a few Newton steps: far quicker on the free server."""

    def __init__(self, C):
        self.C = C

    def _prep(self, X):
        A = np.asarray(X, dtype="float64")
        A = (np.where(np.isnan(A), self.med, A) - self.mu) / self.sd
        return np.column_stack([np.ones(len(A)), A])

    def fit(self, X, y):
        A = np.asarray(X, dtype="float64")
        self.med = np.nanmedian(A, axis=0)
        A = np.where(np.isnan(A), self.med, A)
        self.mu, self.sd = A.mean(axis=0), A.std(axis=0)
        self.sd[self.sd == 0] = 1
        A, y = self._prep(X), np.asarray(y, dtype="float64")
        w, pen = np.zeros(A.shape[1]), np.r_[0, np.full(A.shape[1] - 1, 1 / self.C)]
        for _ in range(15):
            p = 1 / (1 + np.exp(-A @ w))
            step = np.linalg.solve((A * (p * (1 - p))[:, None]).T @ A + np.diag(pen), A.T @ (p - y) + pen * w)
            w -= step
            if np.abs(step).max() < 1e-7:
                break
        self.w = w
        return self

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-self._prep(X) @ self.w))
        return np.column_stack([1 - p, p])


# ------------------------------------------------------------------ index
def long_dataset() -> pd.DataFrame:
    """Monthly table since 1954: S&P 500 (SPY once it exists) and series that go back that far."""
    import data
    old = data.START
    try:
        data.START = "1953-04-01"
        f = {k: data.fetch_fred(s) for k, s in
             {"fedfunds": "FEDFUNDS", "cpi": "CPIAUCSL", "unrate": "UNRATE", "y10": "GS10", "y3m": "TB3MS",
              "y_baa": "BAA"}.items()}
    finally:
        data.START = old
    px = data.fetch_prices(["^GSPC", "SPY"], start="1950-01-01")["Close"]
    g, s = px["^GSPC"].dropna(), px["SPY"].dropna()
    m, ms = g.resample("ME").last(), s.resample("ME").last()
    ret = m.pct_change()
    ret.loc[ms.index[1:]] = ms.pct_change().iloc[1:]      # with dividends as soon as SPY has them
    d = pd.DataFrame({"ret": ret, "close": (1 + ret.fillna(0)).cumprod()})
    d["rvol"] = np.sqrt((np.log(g).diff() ** 2).resample("ME").mean() * 252) * 100
    for k, v in f.items():
        d[k] = v.resample("ME").last()
    d = d.loc["1953-04-30":]
    return d.ffill().iloc[:-1] if data.month_is_open(g.index[-1]) else d.ffill()


def long_features(d):
    f = pd.DataFrame(index=d.index)
    f["mom6"] = d["close"].pct_change(6)
    f["mom12"] = d["close"].pct_change(12)
    f["ma10"] = d["close"] / d["close"].rolling(10).mean() - 1
    f["rvol"] = d["rvol"]
    f["term"] = d["y10"] - d["y3m"]                       # market yields: no lag
    f["cred"] = d["y_baa"] - d["y10"]
    f["d_ff"] = (d["fedfunds"] - d["fedfunds"].shift(6)).shift(1)
    f["infl"] = d["cpi"].pct_change(12).shift(1)
    f["d_unr"] = (d["unrate"] - d["unrate"].shift(6)).shift(1)
    return f


def wf(X, y, horizon, C, start):
    """Expanding walk-forward; the training outcomes end before the test month starts."""
    p, b = pd.Series(np.nan, index=X.index), pd.Series(np.nan, index=X.index)
    for i in range(max(120, X.index.searchsorted(pd.Timestamp(start))), len(X), 3):
        e = i - horizon + 1
        m = FastLogit(C).fit(X.iloc[:e], y.iloc[:e])
        p.iloc[i:i + 3] = m.predict_proba(X.iloc[i:i + 3])[:, 1]
        b.iloc[i:i + 3] = y.iloc[:e].mean()
    return p.dropna(), b.dropna()


def score(p, b, y, a, z):
    p = p.loc[a:z]
    if len(p) < 12:
        return None
    b, y = b.loc[p.index], y.loc[p.index]
    c = p >= b
    rec = [float((c[y == k] == bool(k)).mean()) for k in (0, 1) if (y == k).any()]
    return {"n": len(p), "acc": round(float((c == (y == 1)).mean()), 3), "up": round(float(y.mean()), 3),
            "bal": round(float(np.mean(rec)), 3),
            "skill": round(1 - float(((p - y) ** 2).mean() / ((b - y) ** 2).mean()), 4)}


def index_lab():
    d = long_dataset()
    f = long_features(d)
    sets = {"all": list(f.columns), "price": ["mom6", "mom12", "ma10", "rvol"],
            "macro": ["term", "cred", "d_ff", "infl", "d_unr"],
            "like_now": ["mom6", "rvol", "term", "d_ff", "infl", "d_unr"], "trend_term": ["ma10", "term", "infl"]}
    for h in (1, 3):
        nxt = d["close"].shift(-h) / d["close"] - 1
        t = f.join(nxt.rename("nxt")).dropna()
        yy = (t["nxt"] > 0).astype(int)
        for name, cs in sets.items():
            for C in (1.0, 0.01):
                p, b = wf(t[cs], yy, h, C, "1975-01-01")
                say("index-long", h=h, set=name, C=C, y1975_2012=score(p, b, yy, "1975", "2012"),
                    y2013_2023=score(p, b, yy, "2013", "2023"), y2024=score(p, b, yy, "2024", "2030"))


# ------------------------------------------------------------------ stocks
def stock_lab():
    import company
    import data
    import stocks as S
    names = list(S.STOCKS) + S.TRAINING_UNIVERSE
    raw = data.fetch_prices(names + ["SPY"], start=S.START)
    close, volume = raw["Close"].copy(), raw["Volume"].copy()
    del raw
    gc.collect()
    earn, fund = company.earnings(names), company.fundamentals(names)
    extra = company.wide(close, earn, fund)
    price = list(S.FEATURES)
    sets = {"price": price, "price+earn": price + ["sue", "ear"], "price+fund": price + ["roa", "ag"],
            "price+all": price + ["sue", "ear", "roa", "ag"],
            "simple": ["mom12_1", "vol63", "sue", "ear", "roa", "ag"]}
    if not fund:                       # without data these sets would give meaningless numbers
        sets = {k: v for k, v in sets.items() if "roa" not in v}
    for h in (21, 63):
        panel = S.build_panel(close, volume, h)
        # keep one day in five for training plus every 21st day for testing: less memory
        cal = np.sort(panel["date"].unique())
        panel = panel[panel["date"].isin(set(cal[::5]) | set(cal[::21]))]
        key = pd.MultiIndex.from_frame(panel[["date", "ticker"]])
        for k, w in extra.items():
            panel[k] = w.stack(future_stack=True).reindex(key).values.astype('float32')
        panel[price] = panel[price].astype('float32')
        for name, cs in sets.items():
            for m in S.MODELS:
                r = stock_wf(panel, cal, S.MODELS[m] if m == "boosting" else lambda: FastLogit(0.5), cs, h)
                a, z = r[r["year"] < 2024], r[r["year"] >= 2024]
                say("stock", h=h, set=name, model=m, sel=sm(S, a), hold=sm(S, z),
                    hold_yours=sm(S, z[z["ticker"].isin(S.STOCKS)]),
                    by_year={int(g): sm(S, q)["balanced_accuracy"] for g, q in r.groupby("year")})
        del panel, key
        gc.collect()


def sm(S, d):
    m = S._metrics(d["p"], d["base"], d["y"], d["excess"])
    big = (d["p"] - d["base"]).abs()
    top = d[big >= big.quantile(.7)]                       # the 30% most confident calls
    m["bal_confident"] = S._metrics(top["p"], top["base"], top["y"], top["excess"])["balanced_accuracy"]
    return m


def stock_wf(panel, cal, factory, cols, h):
    train_days, test_days = cal[::5], cal[::21]
    rows = []
    for year in range(2016, pd.Timestamp(cal[-1]).year + 1):
        start = np.datetime64(f"{year}-01-01")
        cut = cal[max(0, np.searchsorted(cal, start) - h - 5)]
        tr = panel[(panel["date"] <= cut) & panel["beat"].notna() & panel["date"].isin(train_days)]
        te = panel[(panel["date"].dt.year == year) & panel["beat"].notna() & panel["date"].isin(test_days)]
        if te.empty:
            continue
        m = factory().fit(tr[cols], tr["beat"].astype(int))
        rows.append(pd.DataFrame({"p": m.predict_proba(te[cols])[:, 1], "base": tr["beat"].mean(),
                                  "y": te["beat"].values, "excess": te["excess"].values,
                                  "ticker": te["ticker"].values, "year": year}))
    return pd.concat(rows)


def factor_check():
    """The live S&P 500 model with and without the credit spread, under the corrected rules."""
    import data
    import features
    import model
    df = data.monthly_dataset()
    for name, cols in {"now": features.FEATURES, "now+baa": features.FEATURES + ["baa"]}.items():
        X, y, _, _ = features.build_features(df, cols)
        say("index", set=name, **model.split_report(y, model.walk(X, y, "logistic")))


def risk_lab():
    """Volatility forecast against the simple guess 'same as last month'."""
    import data
    import risk
    import stocks as S
    names = list(S.STOCKS) + S.TRAINING_UNIVERSE
    close = data.fetch_prices(names + ["SPY", "^VIX"], start=S.START)["Close"].copy()
    vix = close.pop("^VIX")
    d = risk.table(close, vix)
    for name, cols in risk.SETS.items():
        r = risk.walk_forward(d, cols, range(2016, d["date"].dt.year.max() + 1))
        a, z = r[r["year"] < 2024], r[r["year"] >= 2024]
        say("risk", set=name, sel=risk.metrics(a), hold=risk.metrics(z),
            yours=risk.metrics(z[z["ticker"].isin(S.STOCKS)]),
            inside_by_year={int(y): risk.metrics(q)["inside"] for y, q in r.groupby("year")})
    say("today", **risk.forecast(close, vix, list(S.STOCKS)))


JOBS = {"factors": factor_check, "index": index_lab, "stocks": stock_lab, "risk": risk_lab}

if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    for job in sys.argv[1:] or JOBS:
        JOBS[job]()
