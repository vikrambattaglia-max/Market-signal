"""How much could each stock move in the next month? (educational, not financial advice)

Direction is close to unpredictable, the SIZE of the moves is not: calm and nervous
periods last for weeks. The model forecasts the volatility of the next 21 trading days
from the stock's own volatility over 1 week, 1 month, 3 months and 1 year, plus the
market's (SPY and VIX): a linear regression on logarithms (the "HAR" model, Corsi 2009).

The forecast becomes a range: in 8 cases out of 10 the month should end inside it. The
width comes from how past returns really behaved compared with the forecast.
Every test year uses only a model trained on earlier data.
"""
import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
H = 21
YEAR = np.sqrt(252)
SETS = {
    "last_month": None,                                    # the simple guess to beat
    "own": ["v5", "v21", "v63", "v252"],
    "own+market": ["v5", "v21", "v63", "v252", "m21", "vix"],
}
CHOSEN = "own+market"
LOW, HIGH = 0.10, 0.90


def table(close: pd.DataFrame, vix: pd.Series) -> pd.DataFrame:
    """Long table (date, ticker): log volatilities known that day and what happened next."""
    cal = close["SPY"].dropna().index
    px = close.reindex(cal).ffill(limit=3)
    r2 = px.pct_change(fill_method=None) ** 2
    vol = lambda n, m: np.sqrt(r2.rolling(n, min_periods=m).mean() * 252).clip(lower=0.03)
    f = {"v5": vol(5, 4), "v21": vol(21, 15), "v63": vol(63, 40), "v252": vol(252, 150)}
    # new listings: the longest window available stands in for the missing ones
    f["v63"] = f["v63"].fillna(f["v21"])
    f["v252"] = f["v252"].fillna(f["v63"])
    f["next_vol"] = f["v21"].where(r2.rolling(H).count() >= 18).shift(-H)
    f["next_ret"] = px.shift(-H) / px - 1
    mkt = pd.DataFrame({"m21": np.log(f["v21"]["SPY"]),
                        "vix": np.log(vix.reindex(cal).ffill(limit=5) / 100)})
    own = [c for c in px.columns if c != "SPY"]
    # only the days that are used (training, tests, the last week): the free server is small
    use = np.zeros(len(cal), dtype=bool)
    use[::5] = use[::H] = use[-5:] = True
    d = pd.DataFrame({k: v.loc[use, own].astype("float32").stack(future_stack=True) for k, v in f.items()})
    d.index.names = ["date", "ticker"]
    d = d[d["v21"].notna() & d["v5"].notna()]
    for k in ("v5", "v21", "v63", "v252", "next_vol"):
        d[k] = np.log(d[k])
    d = d.reset_index().merge(mkt, left_on="date", right_index=True)
    d.attrs["cal"] = list(cal)
    return d


class Model:
    def fit(self, tr, cols):
        self.cols = cols
        if cols:
            A = np.column_stack([np.ones(len(tr)), tr[cols].values])
            self.w = np.linalg.lstsq(A, tr["next_vol"].values, rcond=None)[0]
        z = tr["next_ret"].values / (np.exp(self.log_vol(tr)) * np.sqrt(H / 252))
        self.z = np.nanquantile(z, [LOW, HIGH])
        return self

    def log_vol(self, d):
        if not self.cols:
            return d["v21"].values
        return np.column_stack([np.ones(len(d)), d[self.cols].values]) @ self.w

    def range(self, d):
        s = np.exp(self.log_vol(d)) * np.sqrt(H / 252)
        return s * self.z[0], s * self.z[1]


def walk_forward(d, cols, years):
    """Predictions for each year from a model that saw only earlier outcomes."""
    cal = np.array(d.attrs["cal"], dtype="datetime64[ns]")
    ok = d.dropna(subset=["next_vol", "next_ret", "vix", "m21"])
    train, test = ok[ok["date"].isin(cal[::5])], ok[ok["date"].isin(cal[::H])]
    out = []
    for y in years:
        i = np.searchsorted(cal, np.datetime64(f"{y}-01-01"))
        te = test[test["date"].dt.year == y]
        if te.empty:
            continue
        m = Model().fit(train[train["date"] <= cal[max(0, i - H - 1)]], cols)
        lo, hi = m.range(te)
        out.append(pd.DataFrame({"ticker": te["ticker"].values, "year": y, "pred": m.log_vol(te),
                                 "real": te["next_vol"].values, "ret": te["next_ret"].values,
                                 "naive": te["v21"].values, "lo": lo, "hi": hi}))
    return pd.concat(out)


def metrics(r) -> dict:
    err = lambda p: float((np.exp(r[p]) - np.exp(r["real"])).abs().mean())
    sse = float(((r["pred"] - r["real"]) ** 2).sum())
    return {
        "tests": int(len(r)),
        "r2": round(1 - sse / float(((r["real"] - r["real"].mean()) ** 2).sum()), 3),
        "error_pts": round(err("pred") * 100, 2),          # average miss, points of yearly volatility
        "naive_error_pts": round(err("naive") * 100, 2),
        "inside": round(float(((r["ret"] >= r["lo"]) & (r["ret"] <= r["hi"])).mean()), 3),  # target 0.80
        "below": round(float((r["ret"] < r["lo"]).mean()), 3),
        "above": round(float((r["ret"] > r["hi"]).mean()), 3),
    }


def level(vol: float) -> str:
    return "low" if vol < 0.25 else "medium" if vol < 0.40 else "high" if vol < 0.60 else "extreme"


def forecast(close: pd.DataFrame, vix: pd.Series, mine, show=None) -> dict:
    """Today's forecast for the stocks to show (default: mine) + the check on 2024 onwards."""
    d = table(close, vix)
    cols = SETS[CHOSEN]
    r = walk_forward(d, cols, range(2024, d["date"].dt.year.max() + 1))
    cal = np.array(d.attrs["cal"], dtype="datetime64[ns]")
    tr = d[d["date"].isin(cal[::5])].dropna(subset=["next_vol", "next_ret", "vix", "m21"])
    m = Model().fit(tr, cols)
    now = d[d["ticker"].isin(show or mine)].dropna(subset=cols).sort_values("date").groupby("ticker").tail(1)
    lo, hi = m.range(now)
    vol = np.exp(m.log_vol(now))
    out = {}
    for t, v, usual, a, b in zip(now["ticker"], vol, np.exp(now["v252"]), lo, hi):
        out[t] = {"vol": round(float(v), 3), "usual": round(float(usual), 3), "low": round(float(a), 3),
                  "high": round(float(b), 3), "level": level(v)}
    rep = {"all": metrics(r), "yours": metrics(r[r["ticker"].isin(mine)])}
    log.warning("risk model check: %s", rep)
    return {"stocks": out, "check": rep}
