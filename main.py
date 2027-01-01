"""FastAPI app: ties the modules together and serves the site (educational only)."""
import importlib
import logging
import os
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse


class Lazy:
    """Imports a module at first use. pandas, scikit-learn and yfinance take many seconds
    to load on the free server: this way the pages are served before they are ready."""

    def __init__(self, name):
        self._name = name

    def __getattr__(self, attr):
        return getattr(importlib.import_module(self._name), attr)


backtest, data, features, model, movers, news, quote, stocks = map(
    Lazy, ["backtest", "data", "features", "model", "movers", "news", "quote", "stocks"])

log = logging.getLogger("market-signal")
DISCLAIMER = ("Educational tool, not financial advice. No guarantee of results. "
              "Backtests often fail live; shorting can lose more than you invest.")
app = FastAPI(title="Market Signal")
_S = {"data": None, "error": None, "t": 0.0, "building": False}
_lock = threading.Lock()
_cpu = threading.Lock()   # one heavy build at a time: the index first, then the stocks
_stocks_ready = threading.Event()


def build_state():
    """Yields the state twice: first with the fast logistic model, so the page can show
    something, then complete with the random forest."""
    df = data.monthly_dataset()
    X, y, nr, latest = features.build_features(df)
    base_wf = model.known_base(y)
    probs = {"logistic": model.walk(X, y, "logistic")}
    selection = features.SELECTION_RESULT
    if os.environ.get("RESELECT") == "1":   # slow: re-run the factor test on fresh data
        cols, steps = model.select_features(df, features.FEATURES, features.CANDIDATES, features.build_features)
        Xc, yc, _, _ = features.build_features(df, cols)
        selection = {"added": [], "chosen_on_2013_2023": [c for c in cols if c not in features.FEATURES],
                     "tried": features.CANDIDATES, "steps": steps,
                     "with": model.split_report(yc, model.walk(Xc, yc, "logistic")),
                     "without": model.split_report(y, probs["logistic"])}
        log.warning("index factor selection: %s", selection)
    idx = probs["logistic"].dropna().index
    clean = lambda s: [None if v != v else round(float(v), 3) for v in s.loc[idx]]

    def state():
        return {
            "as_of": df.attrs.get("as_of") or df.index[-1].strftime("%Y-%m-%d"),
            "base_rate": float(y.mean()),
            "now": {n: model.predict_latest(X, y, latest, n) for n in probs},
            "factors": {k: round(float(v), 4) for k, v in latest.iloc[0].items()},
            "reports": {n: model.accuracy_report(y, probs[n]) for n in probs},
            "selection": selection,
            "backtests": {n: backtest.run_backtest(probs[n], nr, base_wf) for n in probs},
            "chart": {"dates": [d.strftime("%Y-%m") for d in idx],
                      "close": [round(float(v), 2) for v in df["close"].reindex(idx)],
                      "prob": {n: clean(probs[n]) for n in probs}},
        }

    yield state()
    probs["forest"] = model.walk(X, y, "forest")
    yield state()


def refresh(force: bool = False):
    """Rebuild in a background thread (about once an hour) so requests never block."""
    with _lock:
        fresh = _S["data"] and time.time() - _S["t"] < 3600
        if _S["building"] or (fresh and not force):
            return
        _S["building"] = True

    def work():
        try:
            stages = build_state()
            with _cpu:
                first = next(stages)
            if _S["data"] is None:              # never replace a full state with a partial one
                _S.update(data=first, error=None)
            _stocks_ready.wait(300)             # the slow forest goes last, after the stocks
            with _cpu:
                _S.update(data=next(stages), error=None, t=time.time())
        except Exception as exc:  # noqa: BLE001
            log.exception("model build failed")
            _S["error"] = str(exc)
        finally:
            _S["building"] = False

    threading.Thread(target=work, daemon=True).start()


def need() -> dict:
    refresh()
    if _S["data"] is None:
        status = "error" if _S["error"] and not _S["building"] else "loading"
        raise HTTPException(503, detail={"status": status, "error": _S["error"]})
    return _S["data"]


def pick(name: str) -> str:
    if name not in ("logistic", "forest"):
        raise HTTPException(400, "model must be 'logistic' or 'forest'")
    if name not in need()["now"]:
        raise HTTPException(503, detail={"status": "loading", "error": None})
    return name


@app.on_event("startup")
def startup():
    refresh(force=True)
    refresh_stocks(force=True)



@app.get("/api/status")
def status():
    return {"ready": _S["data"] is not None, "building": _S["building"], "error": _S["error"]}


@app.get("/api/signal")
def signal(model_name: str = Query("logistic", alias="model")):
    s, name = need(), pick(model_name)
    p, base = s["now"][name], s["base_rate"]
    return {"model": name, "prob_up": round(p, 3), "signal": model.to_signal(p, base),
            "base_rate": round(base, 3), "edge": round(p - base, 3), "factors": s["factors"],
            "as_of": s["as_of"], "reports": s["reports"], "selection": s.get("selection"), "disclaimer": DISCLAIMER}


@app.get("/api/chart")
def chart():
    return need()["chart"]


@app.get("/api/backtest")
def get_backtest(model_name: str = Query("logistic", alias="model")):
    return {**need()["backtests"][pick(model_name)], "disclaimer": DISCLAIMER}


@app.get("/api/news")
def get_news():
    p = _S["data"]["now"]["logistic"] if _S["data"] else None
    base = _S["data"]["base_rate"] if _S["data"] else 0.62
    try:
        return {"alerts": news.get_alerts(p, base_rate=base), "macro_prob_up": p}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(502, f"news feed unavailable: {exc}")


_ST = {"data": None, "error": None, "t": 0.0, "building": False}


def refresh_stocks(force: bool = False):
    """Same idea as refresh(): get the stock signals in the background. They are computed every
    evening by GitHub Actions (stocks.py); the slow build here is only the plan B."""
    with _lock:
        fresh = _ST["data"] and time.time() - _ST["t"] < 3600
        if _ST["building"] or (fresh and not force):
            return
        _ST["building"] = True

    def work():
        try:
            try:
                ready = stocks.published()
            except Exception as exc:  # noqa: BLE001
                log.warning("published signals not usable, computing them here: %s", exc)
                with _cpu:
                    ready = stocks.get_stocks()
            _ST.update(data=ready, error=None, t=time.time())
        except Exception as exc:  # noqa: BLE001
            log.exception("stock build failed")
            _ST["error"] = str(exc)
        finally:
            _ST["building"] = False
            _stocks_ready.set()

    threading.Thread(target=work, daemon=True).start()


@app.get("/api/stocks")
def get_stocks():
    refresh_stocks()
    if _ST["data"] is None:
        status = "error" if _ST["error"] and not _ST["building"] else "loading"
        raise HTTPException(503, detail={"status": status, "error": _ST["error"]})
    return {**_ST["data"], "disclaimer": DISCLAIMER}


@app.get("/api/paper")
def get_paper():
    refresh_stocks()
    if _ST["data"] is None or not _ST["data"].get("paper"):
        status = "error" if _ST["error"] and not _ST["building"] else "loading"
        raise HTTPException(503, detail={"status": status, "error": _ST["error"]})
    return {**_ST["data"]["paper"], "disclaimer": DISCLAIMER}


def _ticker(t: str) -> str:
    t = (t or "").upper()
    if t not in stocks.STOCKS:
        raise HTTPException(404, detail={"status": "error", "error": "titolo non disponibile"})
    return t


@app.get("/api/quote")
def get_quote(t: str):
    t = _ticker(t)
    try:
        q = quote.get_quote(t)
    except Exception as exc:  # noqa: BLE001
        log.exception("quote failed")
        raise HTTPException(502, detail={"status": "error", "error": str(exc)})
    sig = None
    if _ST["data"]:
        sig = next((x for x in _ST["data"]["stocks"] if x["ticker"] == t), None)
        if sig:
            sig = {k: sig[k] for k in ("signal", "prob_up", "edge", "few_data", "risk", "price")}
    return {**q, "label": stocks.STOCKS[t], "model": sig,
            "model_horizon": stocks.HORIZON, "disclaimer": DISCLAIMER}


SCORECARD = "https://raw.githubusercontent.com/vikrambattaglia-max/Market-signal/data/scorecard.json"


@app.get("/api/scorecard")
def get_scorecard(t: str):
    """Grades computed every evening by GitHub Actions (scorecard.py)."""
    t = _ticker(t)

    def load():
        import requests
        r = requests.get(SCORECARD, timeout=15)
        r.raise_for_status()
        return r.json()

    try:
        d = data._cached("scorecard", 1800, load)
    except Exception as exc:  # noqa: BLE001
        log.warning("scorecard not available: %s", exc)
        raise HTTPException(502, detail={"status": "error", "error": "pagella non disponibile"})
    return {"as_of": d["as_of"], "universe": d["universe"], "card": d["stocks"].get(t), "disclaimer": DISCLAIMER}


CHALLENGE = "https://raw.githubusercontent.com/vikrambattaglia-max/Market-signal/sfida/sfida.json"


@app.get("/api/sfida")
def get_challenge():
    """Site model against the Goldman rebuild, written every evening by GitHub Actions (sfida.py)."""
    def load():
        import requests
        r = requests.get(CHALLENGE, timeout=15)
        r.raise_for_status()
        d = r.json()
        mine = lambda x: x and {**x, "scores": {n: {t: v for t, v in s.items() if t in stocks.STOCKS}
                                                for n, s in x["scores"].items()}}
        return {**d, "rounds": [mine(r) for r in d["rounds"]], "preview": mine(d.get("preview")),
                "names": stocks.STOCKS, "disclaimer": DISCLAIMER}

    try:
        return data._cached("sfida", 1800, load)
    except Exception as exc:  # noqa: BLE001
        log.warning("challenge not available: %s", exc)
        raise HTTPException(502, detail={"status": "error", "error": "sfida non disponibile"})


@app.get("/api/history")
def get_history(t: str, r: str = "1G"):
    t = _ticker(t)
    if r not in quote.RANGES:
        raise HTTPException(400, detail={"status": "error", "error": "periodo non valido"})
    try:
        return quote.get_history(t, r)
    except Exception as exc:  # noqa: BLE001
        log.exception("history failed")
        raise HTTPException(502, detail={"status": "error", "error": str(exc)})


@app.get("/api/movers")
def get_movers():
    try:
        return movers.get_movers()
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(502, f"price data unavailable: {exc}")


HERE = Path(__file__).parent


def page(name: str, kind: str):
    # the header tells sw.js that this is really our file and not Render's waiting page
    return FileResponse(HERE / name, media_type=kind,
                        headers={"X-Market-Signal": "1", "Cache-Control": "no-cache"})


@app.get("/sw.js")
def service_worker():
    return page("sw.js", "text/javascript")


@app.get("/")
def home():
    return page("index.html", "text/html")


@app.get("/how.html")
def how():
    return page("how.html", "text/html")


@app.get("/titolo.html")
def stock_page():
    return page("titolo.html", "text/html")


@app.get("/titolo.js")
def stock_js():
    return page("titolo.js", "text/javascript")


@app.get("/portafoglio.html")
def portfolio_page():
    return page("portafoglio.html", "text/html")


@app.get("/classifica.html")
def ranking_page():
    return page("classifica.html", "text/html")


@app.get("/classifica.js")
def ranking_js():
    return page("classifica.js", "text/javascript")


@app.get("/portfolio.js")
def portfolio_js():
    return page("portfolio.js", "text/javascript")


@app.get("/style.css")
def css():
    return page("style.css", "text/css")


@app.get("/app.js")
def js():
    return page("app.js", "text/javascript")
