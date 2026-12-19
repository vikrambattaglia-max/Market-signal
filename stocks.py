"""UP or DOWN over the next month for a hand-picked list of stocks.

Educational project, not financial advice.

One logistic regression is trained on ALL the stocks together (pooled), on daily data:
  features (all use at most 20 trading days, so recent IPOs can be scored too)
    r5, r20     -> return of the last 5 and 20 trading days (short-term momentum)
    vol20       -> annualised volatility of the last 20 days (risk / fear on the stock)
    dist_ma20   -> distance of the price from its 20-day average (stretched or not)
    spy_r20     -> S&P 500 return of the last 20 days (market mood)
    vix         -> VIX level (fear index)
  target: is the price higher 21 trading days (about one month) later?

Stocks rise in more than half of all months, so the signal is judged against that
base rate: UP = the model is more optimistic than usual, DOWN = less optimistic.
There is no "stay out": the user asked for UP or DOWN only, and the confidence
shows how close each call was.

Honesty check: walk-forward by year. Each year is predicted by a model trained only
on data that ended at least 21 trading days earlier (no overlap with the test year).
"""
import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

log = logging.getLogger(__name__)

STOCKS = {
    "NVDA": "Nvidia",
    "AAPL": "Apple",
    "TSLA": "Tesla",
    "ANT": "Anthropic",
    "SPCX": "SpaceX",
    "MSFT": "Microsoft",
    "META": "Meta",
    "RHM.DE": "Rheinmetall",
    "GOOGL": "Alphabet (Google)",
    "AMZN": "Amazon",
    "TEM": "Tempus AI",
    "NRG": "NRG Energy",
}
FEATURES = ["r5", "r20", "vol20", "dist_ma20", "spy_r20", "vix"]
HORIZON = 21          # trading days, about one month
START = "2012-01-01"
FEW_DAYS = 120        # below this many trading days a stock is flagged "few data"
SPARK = 90            # trading days of prices sent to the page for the mini chart


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def stock_features(close: pd.Series, market: pd.DataFrame) -> pd.DataFrame:
    """Feature rows for one stock. Windows shrink (min 10 days) for very new listings."""
    c = close.dropna()
    ret = c.pct_change()
    f = pd.DataFrame(index=c.index)
    f["r5"] = c.pct_change(5)
    # r20: return over the last 20 days, or since listing if the stock is younger
    f["r20"] = c.pct_change(20).fillna(c / c.iloc[0] - 1)
    f["vol20"] = ret.rolling(20, min_periods=10).std() * np.sqrt(252)
    f["dist_ma20"] = c / c.rolling(20, min_periods=10).mean() - 1
    f = f.join(market.reindex(c.index, method="ffill"))
    f["fwd"] = c.shift(-HORIZON) / c - 1
    f["close"] = c
    return f


def build_panel(prices: pd.DataFrame) -> pd.DataFrame:
    """prices: daily closes, one column per ticker plus SPY and ^VIX."""
    spy = prices["SPY"].dropna()
    market = pd.DataFrame({"spy_r20": spy.pct_change(20), "vix": prices["^VIX"]}).ffill()
    rows = []
    for t in STOCKS:
        if t not in prices or prices[t].dropna().empty:
            log.warning("no prices for %s", t)
            continue
        f = stock_features(prices[t], market)
        f["ticker"] = t
        rows.append(f)
    panel = pd.concat(rows)
    panel.index.name = "date"
    return panel.reset_index()


def walk_forward_report(train: pd.DataFrame, first_year: int = 2016) -> dict:
    """Out-of-sample accuracy by year, one test point every 21 days per stock."""
    preds = []
    for year in sorted(train["date"].dt.year.unique()):
        if year < first_year:
            continue
        start = pd.Timestamp(f"{year}-01-01")
        cutoff = start - pd.tseries.offsets.BDay(HORIZON + 5)
        tr = train[train["date"] < cutoff]
        te = train[(train["date"] >= start) & (train["date"].dt.year == year)]
        te = te[te.groupby("ticker").cumcount() % HORIZON == 0]
        if len(tr) < 500 or te.empty:
            continue
        m = make_model().fit(tr[FEATURES], tr["up"])
        base = tr["up"].mean()
        p = m.predict_proba(te[FEATURES])[:, 1]
        preds.append(pd.DataFrame({"p": p, "base": base, "up": te["up"].values}))
    if not preds:
        return {}
    d = pd.concat(preds)
    call_up = d["p"] >= d["base"]
    hit = (call_up == (d["up"] == 1))
    up_hit = hit[call_up].mean() if call_up.any() else float("nan")
    down_hit = hit[~call_up].mean() if (~call_up).any() else float("nan")
    return {
        "tests": int(len(d)),
        "accuracy": round(float(hit.mean()), 3),
        "baseline_always_up": round(float(d["up"].mean()), 3),
        "balanced_accuracy": round(float(np.nanmean([up_hit, down_hit])), 3),
        "share_called_up": round(float(call_up.mean()), 3),
    }


def predict(panel: pd.DataFrame) -> dict:
    train = panel.dropna(subset=FEATURES + ["fwd"]).copy()
    train["up"] = (train["fwd"] > 0).astype(int)
    base = float(train["up"].mean())
    model = make_model().fit(train[FEATURES], train["up"])

    out = []
    for t, d in panel.groupby("ticker"):
        d = d.dropna(subset=FEATURES)
        if d.empty:
            continue
        last = d.iloc[[-1]]
        p = float(model.predict_proba(last[FEATURES])[0, 1])
        days = int(panel.loc[panel["ticker"] == t, "close"].notna().sum())
        spark = panel.loc[panel["ticker"] == t, "close"].dropna().tail(SPARK)
        out.append({
            "ticker": t,
            "name": STOCKS[t],
            "signal": "UP" if p >= base else "DOWN",
            "prob_up": round(p, 3),
            "edge": round(p - base, 3),
            "confidence": round(abs(p - base), 3),
            "price": round(float(last["close"].iloc[0]), 2),
            "r20": round(float(last["r20"].iloc[0]), 4),
            "vol20": round(float(last["vol20"].iloc[0]), 3),
            "as_of": last["date"].iloc[0].strftime("%Y-%m-%d"),
            "days_of_data": days,
            "few_data": days < FEW_DAYS,
            "spark": [round(float(v), 2) for v in spark],
        })
    out.sort(key=lambda r: r["edge"], reverse=True)
    return {
        "horizon_days": HORIZON,
        "base_rate": round(base, 3),
        "stocks": out,
        "report": walk_forward_report(train),
        "missing": [t for t in STOCKS if t not in {r["ticker"] for r in out}],
    }


def get_stocks(ttl: int = 3600) -> dict:
    """Download prices (cached 1 h), train and score."""
    import data

    def build():
        px = data.fetch_prices(list(STOCKS) + ["SPY", "^VIX"], start=START)["Close"]
        return predict(build_panel(px))

    return data._cached("stocks", ttl, build)
