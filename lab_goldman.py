"""Rebuild of the four pillars Goldman Sachs describes for its stock model (run by GitHub Actions).

Public description (SEC filing 497 and Goldman's own pages, 2026):
  Fundamental Mispricings  good businesses at a fair price  -> earnings and dividends over price, inside the sector
  High Quality Models      solid, sustainable profits       -> steady and growing earnings, calm price
  Sentiment Analysis       improving opinions               -> analyst upgrades, price targets, earnings surprises
  Themes & Trends          links between companies          -> recent moves of the most similar companies
Goldman reads calls, news and reports with language models: those texts are not free, so
sentiment uses analysts' public ratings and links use similar price behaviour instead.

Decided BEFORE looking at any result: signs and equal weights as above; a version replaces
the live model only if, on the 89 stocks of the site, its rank correlation in 2016-2023 has
t >= 2.5 (stricter than before: this is another round of tries) and stays positive in 2024+.
"""
import json
import sys
import time

import numpy as np
import pandas as pd

import factors as F
import lab_big as B

VAL = ["ep_s", "dy_s", "mom60"]
QUA = ["estab", "egrow", "calm"]
SEN = ["upgrades", "targets", "sue", "ear"]
THE = ["peer5", "peer21", "peergap"]
PILLARS = {"mispricing": VAL, "quality": QUA, "sentiment": SEN, "themes": THE}


def say(k, **kw):
    print("GS", k, json.dumps(kw, default=str), flush=True)


def get_analysts(names):
    import yfinance as yf
    out, last = {}, None
    for t in names:
        try:
            d = yf.Ticker(t).upgrades_downgrades
            d = d.rename(columns={c: c.lower() for c in d.columns})
            idx = pd.DatetimeIndex(d.index)
            idx = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
            act = d["action"].map({"up": 1.0, "down": -1.0}).fillna(0.0).values
            if {"currentpricetarget", "priorpricetarget"} <= set(d.columns):
                a, b = (pd.to_numeric(d[c], errors="coerce").values for c in ("currentpricetarget", "priorpricetarget"))
                with np.errstate(all="ignore"):
                    rev = np.where((a > 0) & (b > 0), np.log(a / b), np.nan)
            else:
                rev = np.full(len(d), np.nan)
            out[t] = pd.DataFrame({"act": act, "rev": np.clip(rev, -0.5, 0.5)}, index=idx).sort_index()
        except Exception as exc:  # noqa: BLE001
            last = f"{t}: {type(exc).__name__} {str(exc)[:100]}"
        time.sleep(0.1)
    n = [len(x) for x in out.values()]
    say("analysts", got=len(out), asked=len(names), events=int(sum(n)), changes=int(sum((x["act"] != 0).sum() for x in out.values())),
        targets=int(sum(x["rev"].notna().sum() for x in out.values())),
        targets_from=str(min((x["rev"].dropna().index[0] for x in out.values() if x["rev"].notna().any()), default=None)),
        first=str(min(x.index[0] for x in out.values() if len(x))) if out else None, last_error=last)
    return out


def analyst_factors(ev, cal, cols):
    """Net upgrades and average price-target change of the last 63 days, from the day after."""
    up = pd.DataFrame(0.0, index=cal, columns=cols)
    s, n = up.copy(), up.copy()
    has = pd.DataFrame(False, index=cal, columns=cols)
    for t, d in ev.items():
        pos = cal.searchsorted(d.index, side="right")
        ok = (pos < len(cal)) & (d.index >= cal[0])
        p, d = pos[ok], d[ok]
        if not len(d):
            continue
        a = np.zeros(len(cal)); np.add.at(a, p, d["act"].values); up[t] = a
        r = d["rev"].notna().values
        a = np.zeros(len(cal)); np.add.at(a, p[r], d["rev"].values[r]); s[t] = a
        a = np.zeros(len(cal)); np.add.at(a, p[r], 1.0); n[t] = a
        h = np.zeros(len(cal), bool); h[p[0]:] = True; has[t] = h
    m = n.rolling(63).sum()
    return {"upgrades": up.rolling(63).sum().where(has), "targets": (s.rolling(63).sum() / m.where(m > 0))}


def peer_factors(adj, spy, k=20, step=63, look=252):
    """Each stock's 20 most similar companies (correlation of returns after removing the
    market, past year only, renewed every quarter) and how they moved lately."""
    r = adj.pct_change(fill_method=None)
    m = spy.pct_change(fill_method=None)
    r5, r21 = adj / adj.shift(5) - 1, adj / adj.shift(21) - 1
    out = {x: pd.DataFrame(np.nan, index=adj.index, columns=adj.columns) for x in ("peer5", "peer21")}
    for i in range(look + 1, len(adj), step):
        x = r.iloc[i - look:i]
        good = x.columns[x.notna().mean() > 0.9]
        x = x[good].sub(m.iloc[i - look:i], axis=0).clip(-0.15, 0.15).fillna(0)
        c = np.corrcoef(x.values.T)
        np.fill_diagonal(c, -1)
        w = np.where(c >= np.sort(c, axis=1)[:, [-k]], np.clip(c, 0, None), 0)
        w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-9)
        b = slice(i, min(i + step, len(adj)))
        for name, q in (("peer5", r5), ("peer21", r21)):
            out[name].iloc[b, adj.columns.get_indexer(good)] = q[good].iloc[b].fillna(0).values @ w.T
    out["peergap"] = out["peer21"] - r21                 # the others moved, this one has not yet
    return out


def extra(names, adj, spy, sector):
    f = analyst_factors(get_analysts(names), adj.index, list(names))
    f.update(peer_factors(adj, spy))
    return f


def composite(d):
    """Equal weights: average inside each pillar, then across the four pillars."""
    for name, cols in PILLARS.items():
        d[name] = d[cols].mean(axis=1, skipna=True).groupby(d["date"]).rank(pct=True)
    d["goldman"] = d[list(PILLARS)].fillna(0.5).mean(axis=1)
    return d


def walk(d, cal, test, cols, factory, h):
    y = "y" if h == 21 else "y5"
    ex = "excess" if h == 21 else "excess5"
    tr = d[d["date"].isin(cal[::5]) & d[y].notna() & (d["date"] >= "2012-06")]
    te = d[d["ticker"].isin(test) & d["date"].isin(cal[::h]) & d[ex].notna()]
    X = lambda q: q[cols].fillna(0.5).values - 0.5
    out = []
    for yr in range(2016, cal[-1].year + 1):
        cut = cal[max(0, cal.searchsorted(pd.Timestamp(f"{yr}-01-01")) - h - 5)]
        a, b = tr[tr["date"] <= cut], te[te["date"].dt.year == yr]
        if len(b):
            m = factory().fit(X(a), a[y].values)
            out.append(pd.DataFrame({"date": b["date"], "ticker": b["ticker"], "excess": b[ex], "s": m.predict(X(b))}))
    return pd.concat(out)


def members() -> pd.DataFrame:
    """Day each of today's S&P 500 companies entered the index (renames keep the first date)."""
    import io

    import requests
    r = requests.get(B.SP500, timeout=30)
    r.raise_for_status()
    c = pd.read_csv(io.StringIO(r.text))
    return pd.DataFrame({"ticker": c["Symbol"].str.replace(".", "-", regex=False),
                         "start_date": pd.to_datetime(c["Date added"], errors="coerce"), "end_date": pd.NaT}).dropna(subset=["start_date"])


def fair_check(d, cal, site, cols, now):
    """Second look at a version that passed: today's S&P 500 is a list of winners, and a
    model can score just by liking stocks that later rose enough to be added. Here a stock
    counts, in training and in tests, only on days when it was ALREADY in the index.
    Same rule to pass: t >= 2.5 in 2016-2023 on the site's stocks, still positive in 2024+."""
    m = members()
    ok = pd.Series(False, index=d.index)
    for t, g in m.groupby("ticker"):
        i = d.index[d["ticker"] == t]
        if len(i):
            x = d.loc[i, "date"]
            for a, b in zip(g["start_date"], g["end_date"]):
                ok.loc[i] |= (x >= a) & ((x <= b) if pd.notna(b) else True)
    p = d[ok].copy()
    say("members", dated=len(m), kept=round(float(ok.mean()), 3),
        site_2016=int(p.loc[(p["date"].dt.year == 2016) & p["ticker"].isin(site), "ticker"].nunique()))
    for h in (21, 5):
        p["y" if h == 21 else "y5"] = p.groupby("date")["excess" if h == 21 else "excess5"].rank(pct=True) - 0.5
    p = composite(p)
    for h in (21, 5):
        ex = "excess" if h == 21 else "excess5"
        for tn, test in (("89", site), ("500", sorted(p["ticker"].unique()))):
            q = p[p["ticker"].isin(test) & p["date"].isin(cal[::h]) & p[ex].notna()]
            r = q[["date", "ticker"]].assign(excess=q[ex], s=q["goldman"])
            z = r["date"] >= "2024"
            say("fair", h=h, test=tn, what="goldman", sel=B.report(r[(r["date"] >= "2016") & ~z]), hold=B.report(r[z]))
            for n, cs in (("live", now), ("goldman", cols), ("live+goldman", now + cols)):
                for k in ("ridge", "trees"):
                    r = walk(p, cal, test, cs, B.MODELS[k], h)
                    z = r["date"] >= "2024"
                    say("fair", h=h, test=tn, what=f"{n}/{k}", sel=B.report(r[~z]), hold=B.report(r[z]))
    tr = d[d["date"].isin(cal[::5]) & d["y"].notna() & (d["date"] >= "2012-06") & (d["date"] < "2023-12")]
    for name, x in (("today's list", tr), ("members only", tr[ok.reindex(tr.index)])):
        w = B.MODELS["ridge"]().fit(x[cols].fillna(0.5).values - 0.5, x["y"].values).coef_
        say("weights", data=name, **{c: round(float(v), 3) for c, v in zip(cols, w)})


def main():
    import stocks as S
    d, cal, site = B.build(extra)
    d["y5"] = d.groupby("date")["excess5"].rank(pct=True) - 0.5
    for a, b in (("ep", "ep_s"), ("dy", "dy_s")):         # cheap compared with its own sector
        d[b] = d.groupby(["date", "sector"])[a].rank(pct=True)
    d["calm"] = 1 - d["idiovol"]
    d = composite(d)
    say("coverage", **{c: round(float(d.loc[d["date"] >= "2016", c].notna().mean()), 2) for v in PILLARS.values() for c in v})
    everyone = sorted(d["ticker"].unique())
    cols = [c for v in PILLARS.values() for c in v]
    now = [c for c in d if c.startswith("now_")]
    fair_check(d, cal, site, cols, now)
    if "fair" in sys.argv:
        return
    for h in (21, 5):
        ex = "excess" if h == 21 else "excess5"
        for tn, test in (("89", site), ("500", everyone)):
            q = d[d["ticker"].isin(test) & d["date"].isin(cal[::h]) & d[ex].notna()]
            for a in ["goldman", *PILLARS, *(cols if tn == "500" else [])]:
                r = q.loc[q[a].notna(), ["date", "ticker"]].assign(excess=q[ex], s=q[a])
                z = r["date"] >= "2024"
                e = (r["date"] >= "2016") & ~z
                say("fixed", h=h, test=tn, what=a, sel=B.report(r[e]), hold=B.report(r[z]),
                    yours=B.report(r[z & r["ticker"].isin(S.STOCKS)]) if a == "goldman" else None)
            for n, cs in (("live", now), ("goldman", cols), ("live+goldman", now + cols)):
                for m in ("ridge", "trees"):
                    r = walk(d, cal, test, cs, B.MODELS[m], h)
                    z = r["date"] >= "2024"
                    say("learned", h=h, test=tn, what=f"{n}/{m}", sel=B.report(r[~z]), hold=B.report(r[z]),
                        yours=B.report(r[z & r["ticker"].isin(S.STOCKS)]))


if __name__ == "__main__":
    main()
