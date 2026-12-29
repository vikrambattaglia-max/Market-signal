"""The challenge: the site's stock model against the rebuild of Goldman Sachs' four pillars.

Fake money, from January 2027. GitHub Actions runs this after the US close. On the first
trading day of each month both models write down their signals BEFORE anything happens;
the file lives in the "sfida" branch, where every change stays in the history.

Rule for the winner, fixed on 2026-12-29 before any result: the Goldman rebuild replaces
the site's model only after at least 6 closed months in which it is ahead BOTH in the share
of stocks guessed (on all the 89) AND in the money of the test portfolio (the user's 12).
Otherwise the site's model stays.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

import stocks as S

START, MIN_MONTHS, COST, CASH = "2027-01-01", 6, 0.001, 10_000.0
NAMES = ("site", "goldman")
SITE = list(S.STOCKS) + S.TRAINING_UNIVERSE


def site_scores() -> pd.Series:
    """Exactly the model of the site: probability of beating the S&P 500 minus the average."""
    import data
    raw = data.fetch_prices(SITE + ["SPY"], start=S.START)
    panel = S.build_panel(raw["Close"], raw["Volume"])
    best = max(S.SELECTION, key=S.SELECTION.get)
    tr = S._train_rows(panel, panel.loc[panel["beat"].notna(), "date"].max())
    m = S.MODELS[best]().fit(tr[S.FEATURES], tr["beat"].astype(int))
    now = panel[panel["date"] == panel["date"].max()]
    s = pd.Series(m.predict_proba(now[S.FEATURES])[:, 1] - tr["beat"].mean(), index=now["ticker"])
    s.attrs["date"] = panel["date"].max()
    return s


def goldman_scores() -> pd.Series:
    """Ridge on the four pillars, taught only with companies already in the index at the time."""
    import lab_big as B
    import lab_goldman as G
    d, cal, _ = B.build(G.extra)
    for a, b in (("ep", "ep_s"), ("dy", "dy_s")):
        d[b] = d.groupby(["date", "sector"])[a].rank(pct=True)
    d["calm"] = 1 - d["idiovol"]
    cols = [c for v in G.PILLARS.values() for c in v]
    since = d["ticker"].map(G.members().groupby("ticker")["start_date"].min())
    tr = d[(d["date"] >= since) & d["date"].isin(cal[::5]) & d["excess"].notna() & (d["date"] >= "2012-06")].copy()
    tr["y"] = tr.groupby("date")["excess"].rank(pct=True) - 0.5
    m = B.MODELS["ridge"]().fit(tr[cols].fillna(0.5).values - 0.5, tr["y"].values)
    now = d[(d["date"] == cal[-1]) & d["ticker"].isin(SITE)]
    s = pd.Series(m.predict(now[cols].fillna(0.5).values - 0.5), index=now["ticker"])
    s = s - s.median()                       # UP = better than half of the 89
    s.attrs["date"] = cal[-1]
    return s


def signals() -> dict:
    a, b = site_scores(), goldman_scores()
    if a.attrs["date"] != b.attrs["date"]:
        sys.exit(f"different last days: {a.attrs['date']} / {b.attrs['date']}")
    both = [t for t in SITE if t in a.index and t in b.index]
    if len(both) < 80:
        sys.exit(f"only {len(both)} stocks with both signals")
    return {"date": a.attrs["date"].strftime("%Y-%m-%d"),
            "scores": {n: {t: round(float(s[t]), 5) for t in both} for n, s in zip(NAMES, (a, b))}}


def measure(rd: dict, close: pd.DataFrame, end) -> dict:
    """How a round went from its day to `end` (prices adjusted for splits and dividends)."""
    p0, p1 = close.loc[:rd["date"]].iloc[-1], close.loc[:end].iloc[-1]
    ret = (p1 / p0 - 1).dropna()
    spy = float(ret["SPY"])
    mine = [t for t in S.STOCKS if t in rd["scores"]["site"] and t in ret]
    out = {"to": pd.Timestamp(end).strftime("%Y-%m-%d"), "spy": round(spy, 5),
           "bench": round(float(ret[mine].mean()) - COST, 5),
           "ret": {t: round(float(ret[t]), 5) for t in mine}, "models": {}}
    for n in NAMES:
        s = pd.Series(rd["scores"][n])
        s = s[s.index.isin(ret.index)]
        r = ret[s.index]
        win = r > r.median()                  # did it do better than half of the others?
        call = s >= s.median()
        ic = s.corr(r, method="spearman")     # undefined on the first day: nothing has moved yet
        side = np.where(s[mine] >= 0, 1, -1)
        out["models"][n] = {"hit": round(float((win == call).mean()), 4),
                            "ic": round(float(ic), 4) if np.isfinite(ic) else None, "n": int(len(s)),
                            "port": round(float((side * ret[mine]).mean()) - COST, 5)}
    return out


def standing(rounds: list) -> dict:
    """Totals of the closed months and the decision, by the fixed rule above."""
    done = [r["result"] for r in rounds if r.get("closed")]
    k = {"months": len(done), "need": MIN_MONTHS, "use": "site", "decided": len(done) >= MIN_MONTHS, "models": {}}
    for n in NAMES:
        k["models"][n] = {"hit": round(float(np.mean([d["models"][n]["hit"] for d in done])), 4) if done else None,
                          "cash": round(CASH * float(np.prod([1 + d["models"][n]["port"] for d in done])), 2)}
    k["bench"] = round(CASH * float(np.prod([1 + d["bench"] for d in done])), 2)
    if k["decided"]:
        a, b = k["models"]["site"], k["models"]["goldman"]
        k["use"] = "goldman" if b["hit"] > a["hit"] and b["cash"] > a["cash"] else "site"
    return k


def is_closed(day, now=None) -> bool:
    """The day's prices are final (US close is 21:00 UTC in winter, 20:00 in summer)."""
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now("UTC").tz_localize(None)
    return now >= pd.Timestamp(day).normalize() + pd.Timedelta(hours=21, minutes=30)


def update(book: dict, close: pd.DataFrame, get_signals, now=None) -> dict:
    """close: adjusted prices of the 89 + SPY on SPY's calendar."""
    if not is_closed(close.index[-1], now):
        close = close.iloc[:-1]
    last = close.index[-1]
    rounds = book.setdefault("rounds", [])
    month = last.strftime("%Y-%m")
    if last >= pd.Timestamp(START) and (not rounds or rounds[-1]["date"][:7] != month):
        new = get_signals()
        if new["date"] != last.strftime("%Y-%m-%d"):
            sys.exit(f"signals of {new['date']}, prices of {last.date()}: trying again tomorrow")
        if rounds:
            rounds[-1].update(result=measure(rounds[-1], close, last), closed=True)
        rounds.append({**new, "closed": False})
        book.pop("preview", None)
    elif not rounds and "preview" not in book:
        book["preview"] = get_signals()
    if rounds and not rounds[-1]["closed"]:
        rounds[-1]["result"] = measure(rounds[-1], close, last)
    book.update(start=START, as_of=last.strftime("%Y-%m-%d"), standing=standing(rounds))
    return book


def main(path):
    import data
    book = json.load(open(path)) if os.path.exists(path) else {}
    close = data.fetch_prices(SITE + ["SPY"], start="2026-11-01")["Close"]
    close = close.reindex(close["SPY"].dropna().index).ffill(limit=5)
    book = update(book, close, signals)
    with open(path, "w") as f:
        json.dump(book, f, allow_nan=False, indent=1)
    print(json.dumps({k: v for k, v in book.items() if k != "rounds"})[:3000])


if __name__ == "__main__":
    main(sys.argv[1])
