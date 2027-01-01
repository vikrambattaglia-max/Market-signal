"""Monthly signals for a hand-picked list of stocks (educational, not financial advice).

What the model predicts
    Will the stock do BETTER (SU) or WORSE (GIÙ) than the S&P 500 over the next
    21 trading days (about one month)? Whether a single stock goes up or down in a
    month is mostly decided by the whole market, which is close to unpredictable.
    Which stocks beat the others is easier to learn, and it is what matters when
    choosing what to buy or sell.

How it learns
    - Universe: ~85 large stocks from every sector + your 12, so the model sees many
      more examples than your 12 alone. (Bias: these are today's big companies, so
      the past looks rosier than it was.)
    - Features, each turned into a rank between 0 and 1 across all stocks on the
      same day (robust to outliers, comparable across years):
        r21      last month's return (short-term reversal)
        r63      3-month momentum
        r126     6-month momentum
        mom12_1  12-month momentum skipping the last month (the classic factor)
        vol21, vol63  volatility (low-volatility stocks tend to do better)
        hi252    distance from the 52-week high
        ma50     distance from the 50-day average
        volu     recent volume versus the last year
      Recent IPOs (Anthropic, SpaceX) miss the long features: the gradient boosting
      model handles missing values natively.
    - Two candidate models: logistic regression and gradient boosting (shallow trees,
      strong regularisation). The winner is chosen ONLY on 2016-2023 walk-forward
      tests; 2024 onwards is a hold-out that never influenced any choice, and its
      result is what the site shows as "verified accuracy".

No look-ahead: every test year is predicted by a model trained on data that ended
at least 25 trading days before the year started.
"""
import json
import logging
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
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
# extra stocks used only to teach the model (never shown as signals)
TRAINING_UNIVERSE = [
    "AVGO", "ORCL", "ADBE", "CRM", "AMD", "INTC", "QCOM", "TXN", "CSCO", "IBM", "NFLX",
    "JPM", "BAC", "WFC", "GS", "MS", "C", "AXP", "BLK", "SCHW", "V", "MA",
    "JNJ", "UNH", "PFE", "MRK", "ABBV", "LLY", "TMO", "ABT", "BMY", "AMGN", "GILD", "CVS", "MDT",
    "XOM", "CVX", "COP", "SLB", "OXY", "EOG",
    "PG", "KO", "PEP", "WMT", "COST", "HD", "LOW", "MCD", "NKE", "SBUX", "TGT", "DIS",
    "CAT", "DE", "BA", "GE", "HON", "LMT", "RTX", "NOC", "UPS", "UNP", "MMM",
    "NEE", "DUK", "SO", "LIN", "APD", "FCX", "NEM", "T", "VZ", "CMCSA", "PLD", "AMT", "SPG",
]
EXTRA_NAMES = {
    "AVGO": "Broadcom", "ORCL": "Oracle", "ADBE": "Adobe", "CRM": "Salesforce", "AMD": "AMD",
    "INTC": "Intel", "QCOM": "Qualcomm", "TXN": "Texas Instruments", "CSCO": "Cisco", "IBM": "IBM",
    "NFLX": "Netflix", "JPM": "JPMorgan Chase", "BAC": "Bank of America", "WFC": "Wells Fargo",
    "GS": "Goldman Sachs", "MS": "Morgan Stanley", "C": "Citigroup", "AXP": "American Express",
    "BLK": "BlackRock", "SCHW": "Charles Schwab", "V": "Visa", "MA": "Mastercard",
    "JNJ": "Johnson & Johnson", "UNH": "UnitedHealth", "PFE": "Pfizer", "MRK": "Merck",
    "ABBV": "AbbVie", "LLY": "Eli Lilly", "TMO": "Thermo Fisher", "ABT": "Abbott",
    "BMY": "Bristol Myers Squibb", "AMGN": "Amgen", "GILD": "Gilead", "CVS": "CVS Health",
    "MDT": "Medtronic", "XOM": "ExxonMobil", "CVX": "Chevron", "COP": "ConocoPhillips",
    "SLB": "SLB", "OXY": "Occidental", "EOG": "EOG Resources", "PG": "Procter & Gamble",
    "KO": "Coca-Cola", "PEP": "PepsiCo", "WMT": "Walmart", "COST": "Costco", "HD": "Home Depot",
    "LOW": "Lowe's", "MCD": "McDonald's", "NKE": "Nike", "SBUX": "Starbucks", "TGT": "Target",
    "DIS": "Disney", "CAT": "Caterpillar", "DE": "Deere", "BA": "Boeing", "GE": "GE Aerospace",
    "HON": "Honeywell", "LMT": "Lockheed Martin", "RTX": "RTX", "NOC": "Northrop Grumman",
    "UPS": "UPS", "UNP": "Union Pacific", "MMM": "3M", "NEE": "NextEra Energy",
    "DUK": "Duke Energy", "SO": "Southern Company", "LIN": "Linde", "APD": "Air Products",
    "FCX": "Freeport-McMoRan", "NEM": "Newmont", "T": "AT&T", "VZ": "Verizon", "CMCSA": "Comcast",
    "PLD": "Prologis", "AMT": "American Tower", "SPG": "Simon Property",
}
TOP = 5                  # length of the ranking over the whole universe
FEATURES = ["r21", "r63", "r126", "mom12_1", "vol21", "vol63", "hi252", "ma50", "volu"]
HORIZON = 21
START = "2010-01-01"
STEP = 5                 # training rows: one every 5 trading days (less overlap, faster)
SELECT_YEARS = range(2016, 2024)   # model choice happens here
HOLDOUT_FROM = 2024                # never used for any choice
# Result of the model choice on SELECT_YEARS, measured by the live site on 2026-12-24.
# Those years are over, so it is not recomputed at every start (it took minutes on the
# free server). Set RESELECT=1 to measure it again, e.g. after changing the features.
SELECTION = {"logistic": 0.498, "boosting": 0.489}
FEW_DAYS = 120
SPARK = 90


# ------------------------------------------------------------------ models
def make_logit():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=0.5, max_iter=1000))


def make_gbm():
    return HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=300,
        l2_regularization=1.0, random_state=0)


MODELS = {"logistic": make_logit, "boosting": make_gbm}
LABELS = {"logistic": "Regressione logistica", "boosting": "Gradient boosting"}


# ------------------------------------------------------------------ data
def wide_features(close: pd.DataFrame, volume: pd.DataFrame) -> dict:
    """close/volume: SPY trading calendar x tickers. Returns {feature: wide frame}."""
    ret = close.pct_change(fill_method=None)
    f = {
        "r21": close / close.shift(21) - 1,
        "r63": close / close.shift(63) - 1,
        "r126": close / close.shift(126) - 1,
        "mom12_1": close.shift(21) / close.shift(252) - 1,
        "vol21": ret.rolling(21, min_periods=10).std(),
        "vol63": ret.rolling(63, min_periods=30).std(),
        "hi252": close / close.rolling(252, min_periods=20).max() - 1,
        "ma50": close / close.rolling(50, min_periods=20).mean() - 1,
        "volu": volume.rolling(21, min_periods=10).mean()
                / volume.rolling(252, min_periods=60).mean() - 1,
    }
    # very new listings: return since IPO stands in for r21
    since = close / close.bfill().iloc[0] - 1
    f["r21"] = f["r21"].fillna(since.where(close.notna()))
    # cross-sectional rank on each day: 0 = lowest, 1 = highest
    return {k: v.drop(columns=["SPY"], errors="ignore").rank(axis=1, pct=True) for k, v in f.items()}


def build_panel(close: pd.DataFrame, volume: pd.DataFrame, horizon: int = HORIZON) -> pd.DataFrame:
    """Long table: date, ticker, features, close, excess (vs SPY), beat."""
    cal = close["SPY"].dropna().index
    close = close.reindex(cal).ffill(limit=3)
    volume = volume.reindex(cal).ffill(limit=3)
    feats = wide_features(close, volume)
    fwd = close.shift(-horizon) / close - 1
    excess = fwd.sub(fwd["SPY"], axis=0).drop(columns="SPY")
    parts = {k: v.stack(future_stack=True) for k, v in feats.items()}
    parts["close"] = close.drop(columns="SPY").stack(future_stack=True)
    parts["excess"] = excess.stack(future_stack=True)
    panel = pd.DataFrame(parts)
    panel.index.names = ["date", "ticker"]
    panel = panel.reset_index()
    panel = panel[panel["close"].notna() & panel["r21"].notna()]
    panel["beat"] = np.where(panel["excess"].notna(), (panel["excess"] > 0).astype(float), np.nan)
    return panel


def _train_rows(panel, cutoff):
    tr = panel[(panel["date"] <= cutoff) & panel["beat"].notna()]
    days = np.sort(tr["date"].unique())[::STEP]
    return tr[tr["date"].isin(days)]


# ------------------------------------------------------------------ evaluation
def _metrics(p, base, y, excess):
    p, base, y, excess = map(np.asarray, (p, base, y, excess))
    call = p >= base
    hit = call == (y == 1)
    up_hit = hit[call].mean() if call.any() else np.nan
    dn_hit = hit[~call].mean() if (~call).any() else np.nan
    spread = excess[call].mean() - excess[~call].mean() if call.any() and (~call).any() else np.nan
    return {
        "tests": int(len(y)),
        "accuracy": round(float(hit.mean()), 3),
        "baseline": round(float(max(y.mean(), 1 - y.mean())), 3),
        "balanced_accuracy": round(float(np.nanmean([up_hit, dn_hit])), 3),
        "spread_pct": round(float(spread) * 100, 2),   # SU minus GIÙ, % per month
    }


def walk_forward(panel, factory, years):
    """Out-of-sample predictions for the given years (one test point per stock every 21 days)."""
    cal = np.sort(panel["date"].unique())
    rows = []
    for year in years:
        start = pd.Timestamp(f"{year}-01-01")
        i = np.searchsorted(cal, np.datetime64(start))
        if i >= len(cal):
            continue
        cutoff = pd.Timestamp(cal[max(0, i - HORIZON - 5)])
        tr = _train_rows(panel, cutoff)
        te = panel[(panel["date"] >= start) & (panel["date"].dt.year == year) & panel["beat"].notna()]
        te = te[te["date"].isin(np.sort(te["date"].unique())[::HORIZON])]
        if len(tr) < 2000 or te.empty:
            continue
        m = factory().fit(tr[FEATURES], tr["beat"].astype(int))
        rows.append(pd.DataFrame({
            "p": m.predict_proba(te[FEATURES])[:, 1], "base": tr["beat"].mean(),
            "y": te["beat"].values, "excess": te["excess"].values,
            "ticker": te["ticker"].values, "date": te["date"].values, "year": year}))
    return pd.concat(rows) if rows else pd.DataFrame()


def evaluate(panel) -> dict:
    """Pick the model on 2016-2023, then measure the winner on the untouched hold-out."""
    last = int(panel.loc[panel["beat"].notna(), "date"].dt.year.max())
    score = dict(SELECTION)
    if os.environ.get("RESELECT"):
        sel = {n: walk_forward(panel, f, SELECT_YEARS) for n, f in MODELS.items()}
        score = {n: _metrics(d["p"], d["base"], d["y"], d["excess"])["balanced_accuracy"]
                 for n, d in sel.items() if not d.empty}
    best = max(score, key=score.get) if score else "logistic"
    hold = walk_forward(panel, MODELS[best], range(HOLDOUT_FROM, last + 1)).reset_index(drop=True)
    out = {"chosen": best, "chosen_label": LABELS[best], "selection": score}
    if not hold.empty:
        mine = hold[hold["ticker"].isin(STOCKS)]
        out["holdout"] = _metrics(hold["p"], hold["base"], hold["y"], hold["excess"])
        out["holdout_yours"] = (_metrics(mine["p"], mine["base"], mine["y"], mine["excess"])
                                if len(mine) > 30 else None)
        out["picks"] = {"yours": picks_check(mine, 1), "all": picks_check(hold, TOP)}
        out["holdout_years"] = f"{HOLDOUT_FROM}–{last}"
    log.warning("stock model evaluation: %s", out)
    return out


def picks_check(d: pd.DataFrame, n: int) -> dict | None:
    """What happened to the n stocks at the top and at the bottom of the ranking, each month."""
    top, low, best, worst, total = [], [], 0, 0, 0
    for _, g in d.groupby("date"):
        if len(g) < 2 * n + 2:
            continue
        g = g.assign(edge=g["p"] - g["base"]).sort_values("edge", ascending=False)
        top.append(g["excess"].head(n).mean())
        low.append(g["excess"].tail(n).mean())
        best += int(g["excess"].idxmax() in g.index[:n]) if g.index.is_unique else 0
        worst += int(g["excess"].idxmin() in g.index[-n:]) if g.index.is_unique else 0
        total += len(g)
    if len(top) < 12:
        return None
    top, low = np.array(top), np.array(low)
    gap = top - low
    return {"months": len(top), "n": n,
            "top_pct": round(float(top.mean()) * 100, 2), "low_pct": round(float(low.mean()) * 100, 2),
            "top_beats_low": round(float((gap > 0).mean()), 3),      # 0.5 = chance
            "gap_t": round(float(gap.mean() / gap.std(ddof=1) * np.sqrt(len(gap))), 2),  # under 2 = could be luck
            "best_found": round(best / len(top), 3), "worst_found": round(worst / len(top), 3),
            "chance": round(n * len(top) / total, 3)}


# ------------------------------------------------------------------ the old model (for "before")
def old_report(close: pd.DataFrame, vix: pd.Series) -> dict:
    """Balanced accuracy of the previous model (absolute up/down, 12 stocks, short
    features) on the same hold-out years, to show before vs after."""
    try:
        spy = close["SPY"].dropna()
        mkt = pd.DataFrame({"spy_r20": spy.pct_change(20), "vix": vix}).ffill()
        rows = []
        for t in STOCKS:
            if t not in close:
                continue
            c = close[t].dropna()
            if len(c) < 300:
                continue
            r = c.pct_change()
            f = pd.DataFrame({"r5": c.pct_change(5), "r20": c.pct_change(20),
                              "vol20": r.rolling(20).std(), "dist": c / c.rolling(20).mean() - 1},
                             index=c.index).join(mkt.reindex(c.index, method="ffill"))
            f["y"] = (c.shift(-HORIZON) / c - 1 > 0).astype(float).where(c.shift(-HORIZON).notna())
            rows.append(f.dropna())
        d = pd.concat(rows).sort_index()
        X = ["r5", "r20", "vol20", "dist", "spy_r20", "vix"]
        res = []
        for year in range(HOLDOUT_FROM, d.index.year.max() + 1):
            s = pd.Timestamp(f"{year}-01-01")
            tr = d[d.index < s - pd.tseries.offsets.BDay(HORIZON + 5)]
            te = d[d.index.year == year].iloc[::HORIZON]
            if te.empty:
                continue
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(tr[X], tr["y"])
            p, b = m.predict_proba(te[X])[:, 1], tr["y"].mean()
            res.append(pd.DataFrame({"call": p >= b, "y": te["y"].values}))
        r = pd.concat(res)
        hit = r["call"] == (r["y"] == 1)
        out = {"balanced_accuracy": round(float(np.nanmean([hit[r["call"]].mean(), hit[~r["call"]].mean()])), 3),
               "tests": int(len(r))}
        log.warning("old stock model hold-out: %s", out)
        return out
    except Exception:  # noqa: BLE001
        log.exception("old model report failed")
        return {}


# ------------------------------------------------------------------ today's signals
def predict(panel, close, vix=None) -> dict:
    ev = evaluate(panel)
    best = ev["chosen"]
    cutoff = panel.loc[panel["beat"].notna(), "date"].max()
    tr = _train_rows(panel, cutoff)
    model = MODELS[best]().fit(tr[FEATURES], tr["beat"].astype(int))
    base = float(tr["beat"].mean())

    today = panel[panel["ticker"].isin(STOCKS)].sort_values("date").groupby("ticker").tail(1)
    danger = safe_risk(close, vix)
    probs = model.predict_proba(today[FEATURES])[:, 1]
    out = []
    for (_, r), p in zip(today.iterrows(), probs):
        t = r["ticker"]
        c = close[t].dropna()
        days = int(len(c))
        out.append({
            "ticker": t, "name": STOCKS[t],
            "signal": "UP" if p >= base else "DOWN",
            "prob_up": round(float(p), 3), "edge": round(float(p - base), 3),
            "confidence": round(float(abs(p - base)), 3),
            "price": round(float(c.iloc[-1]), 2),
            "r20": round(float(c.iloc[-1] / c.iloc[max(0, len(c) - 21)] - 1), 4),
            "as_of": c.index[-1].strftime("%Y-%m-%d"),
            "days_of_data": days, "few_data": days < FEW_DAYS,
            "spark": [round(float(v), 2) for v in c.tail(SPARK)],
            "risk": danger["stocks"].get(t),
        })
    out.sort(key=lambda x: x["edge"], reverse=True)

    # the same ranking over every stock the model knows
    last = panel["date"].max()
    wide = panel[panel["date"] == last]
    score = pd.Series(model.predict_proba(wide[FEATURES])[:, 1] - base, index=wide["ticker"]).sort_values(ascending=False)
    row = lambda t: {"ticker": t, "name": STOCKS.get(t) or EXTRA_NAMES.get(t, t), "mine": t in STOCKS,
                     "edge": round(float(score[t]), 3), "prob_up": round(float(score[t] + base), 3),
                     "risk": danger["stocks"].get(t)}
    ranking = {"top": [row(t) for t in score.index[:TOP]],
               "low": [row(t) for t in score.index[::-1][:TOP]], "total": len(score)}
    report = ev.get("holdout") or {}
    return {
        "target": "beat_spy",
        "horizon_days": HORIZON,
        "base_rate": round(base, 3),
        "model": ev["chosen_label"],
        "stocks": out,
        "ranking": ranking,
        "as_of": last.strftime("%Y-%m-%d"),
        "evaluation": ev,
        "report": {**report, "baseline_always_up": report.get("baseline")} if report else {},
        "before": old_report(close, vix) if vix is not None else {},
        "risk_check": danger["check"],
        "universe_size": int(panel["ticker"].nunique()),
        "missing": [t for t in STOCKS if t not in set(today["ticker"])],
        "paper": safe_paper(panel, close, best),
    }


def safe_risk(close, vix) -> dict:
    """Expected size of next month's move (risk.py). The signals must work even if this fails."""
    try:
        import risk
        return risk.forecast(close, vix, list(STOCKS), list(STOCKS) + TRAINING_UNIVERSE)
    except Exception:  # noqa: BLE001
        log.exception("risk forecast failed")
        return {"stocks": {}, "check": None}


def get_stocks(ttl: int = 6 * 3600) -> dict:
    """Download ~95 tickers (cached 6 h), evaluate, train and score."""
    import data

    def build():
        tickers = list(STOCKS) + TRAINING_UNIVERSE + ["SPY", "^VIX"]
        raw = data.fetch_prices(tickers, start=START)
        close, volume = raw["Close"].copy(), raw["Volume"].copy()
        vix = close.pop("^VIX") if "^VIX" in close else None
        volume = volume.drop(columns=["^VIX"], errors="ignore")
        panel = build_panel(close, volume)
        log.warning("stock panel: %d rows, %d tickers", len(panel), panel["ticker"].nunique())
        return predict(panel, close, vix)

    return data._cached("stocks", ttl, build)


# ------------------------------------------------------------------ evening file
PUBLISHED = "https://raw.githubusercontent.com/vikrambattaglia-max/Market-signal/segnali/stocks.json"
MAX_AGE = 4 * 86400      # Friday evening's file must last until Monday evening


def published(now: float | None = None) -> dict:
    """The result of get_stocks() written every evening by GitHub Actions. Raises if it is
    missing, too old or made for another list of stocks: then the site computes it itself."""
    import requests
    r = requests.get(PUBLISHED, timeout=15)
    r.raise_for_status()
    d = r.json()
    age = (now or time.time()) - d["built_at"]
    if age > MAX_AGE:
        raise ValueError(f"published signals are {age / 86400:.1f} days old")
    if {x["ticker"] for x in d["stocks"]} | set(d["missing"]) != set(STOCKS):
        raise ValueError("published signals are for another list of stocks")
    return d


def publish(path: str):
    """Compute everything and write it, unless the download was clearly incomplete."""
    d = get_stocks()
    wanted = len(STOCKS) + len(TRAINING_UNIVERSE)
    if d["universe_size"] < wanted - 5 or len(d["missing"]) > 2 or not d["paper"] or not d["risk_check"]:
        sys.exit(f"incomplete: {d['universe_size']} of {wanted} stocks, missing {d['missing']}, "
                 f"portfolio {bool(d['paper'])}, risk {bool(d['risk_check'])}")
    with open(path, "w") as f:
        json.dump({**d, "built_at": int(time.time())}, f, allow_nan=False)
    print(f"{path}: prices of {d['as_of']}, {d['universe_size']} stocks, missing {d['missing']}")


# ------------------------------------------------------------------ paper portfolio
CASH = 10_000.0
COST = 0.001
FORWARD_START = "2026-12-01"
PAST_MONTHS = 12


def safe_paper(panel, close, model_name):
    try:
        return paper(panel, close, model_name)
    except Exception:  # noqa: BLE001
        log.exception("paper portfolio failed")
        return None


def _px_at(s: pd.Series, d):
    s = s.loc[:d].dropna()
    return float(s.iloc[-1]) if len(s) else None


def paper(panel, close, model_name) -> dict:
    """10,000 $ split equally: long the SU stocks, short the GIÙ ones, rebalanced monthly.
    Each month's calls come from a model trained only on outcomes known that day
    (refitted once per quarter to keep the free server fast)."""
    cal = pd.DatetimeIndex(np.sort(panel["date"].unique()))
    as_of = cal[-1]
    firsts = pd.DatetimeIndex(pd.Series(cal, index=cal).groupby([cal.year, cal.month]).first().values)
    mine = panel[panel["ticker"].isin(STOCKS)]
    fitted = {}

    def calls_at(d):
        i = cal.get_indexer([d])[0]
        cutoff = cal[max(0, i - HORIZON - 1)]
        q = (cutoff.year, (cutoff.month - 1) // 3)
        if q not in fitted:
            tr = _train_rows(panel, cutoff)
            fitted[q] = (MODELS[model_name]().fit(tr[FEATURES], tr["beat"].astype(int)), tr["beat"].mean())
        m, base = fitted[q]
        today = mine[mine["date"] == d]
        if today.empty:
            return {}
        p = m.predict_proba(today[FEATURES])[:, 1]
        return {t: (1 if pi >= base else -1) for t, pi in zip(today["ticker"], p)}

    def run(dates, end):
        strat, bench, periods, rows = [CASH], [CASH], [], []
        for d, e in zip(dates, list(dates[1:]) + [end]):
            if e <= d:
                continue
            new = []
            for t, side in calls_at(d).items():
                a, b = _px_at(close[t], d), _px_at(close[t], e)
                if a and b:
                    new.append((t, side, a, b, b / a - 1))
            if not new:
                continue
            rows = new
            r_s = float(np.mean([s * r for _, s, _, _, r in rows])) - COST
            r_b = float(np.mean([r for *_, r in rows]))
            strat.append(round(strat[-1] * (1 + r_s), 2))
            bench.append(round(bench[-1] * (1 + r_b), 2))
            periods.append({"from": d.strftime("%Y-%m-%d"), "to": e.strftime("%Y-%m-%d"), "n": len(rows),
                            "longs": sum(s > 0 for _, s, *_ in rows), "shorts": sum(s < 0 for _, s, *_ in rows),
                            "strat": round(r_s, 4), "bench": round(r_b, 4)})
        dates_out = [p["from"] for p in periods] + ([periods[-1]["to"]] if periods else [])
        return {"dates": dates_out, "strat": strat, "bench": bench, "periods": periods}, rows

    done = firsts[firsts <= as_of]
    past, _ = run(done[-(PAST_MONTHS + 1):-1], done[-1])
    fwd_dates = firsts[firsts >= pd.Timestamp(FORWARD_START)]
    forward, rows = run(fwd_dates, as_of)
    forward["start"] = fwd_dates[0].strftime("%Y-%m-%d") if len(fwd_dates) else None
    forward["open"] = [{
        "ticker": t, "name": STOCKS[t], "side": s, "entry": round(a, 2), "now": round(b, 2),
        "ret": round(r, 4), "pnl": round(s * r, 4), "currency": "EUR" if t.endswith(".DE") else "USD",
    } for t, s, a, b, r in sorted(rows, key=lambda x: -x[1] * x[4])]
    return {"as_of": as_of.strftime("%Y-%m-%d"), "cash": CASH, "cost": COST,
            "forward": forward, "past": past}


if __name__ == "__main__":
    publish(sys.argv[1])
