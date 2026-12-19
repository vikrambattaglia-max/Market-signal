"""FastAPI app: ties the modules together and serves the site (educational only)."""
import logging
import threading
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

import backtest
import data
import features
import model
import movers
import news
import quote
import stocks

log = logging.getLogger("market-signal")
DISCLAIMER = ("Educational tool, not financial advice. No guarantee of results. "
              "Backtests often fail live; shorting can lose more than you invest.")
app = FastAPI(title="Market Signal")
_S = {"data": None, "error": None, "t": 0.0, "building": False}
_lock = threading.Lock()


def build_state() -> dict:
    df = data.monthly_dataset()
    X, y, nr, latest = features.build_features(df)
    probs = model.compare_models(X, y)
    base_wf = y.expanding().mean().shift(1)   # share of up months known at each date
    idx = probs["logistic"].dropna().index
    clean = lambda s: [None if np.isnan(v) else round(float(v), 3) for v in s.loc[idx]]
    return {
        "as_of": df.index[-1].strftime("%Y-%m-%d"),
        "base_rate": float(y.mean()),
        "now": {n: model.predict_latest(X, y, latest, n) for n in model.MODELS},
        "factors": {k: round(float(v), 4) for k, v in latest.iloc[0].items()},
        "reports": {n: model.accuracy_report(y, probs[n]) for n in probs},
        "backtests": {n: backtest.run_backtest(probs[n], nr, base_wf) for n in probs},
        "chart": {"dates": [d.strftime("%Y-%m") for d in idx],
                  "close": [round(float(v), 2) for v in df["close"].reindex(idx)],
                  "prob": {n: clean(probs[n]) for n in probs}},
    }


def refresh(force: bool = False):
    """Rebuild in a background thread (about once an hour) so requests never block."""
    with _lock:
        fresh = _S["data"] and time.time() - _S["t"] < 3600
        if _S["building"] or (fresh and not force):
            return
        _S["building"] = True

    def work():
        try:
            _S.update(data=build_state(), error=None, t=time.time())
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
    if name not in model.MODELS:
        raise HTTPException(400, "model must be 'logistic' or 'forest'")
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
            "as_of": s["as_of"], "reports": s["reports"], "disclaimer": DISCLAIMER}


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
    """Same idea as refresh(): build the stock signals in the background."""
    with _lock:
        fresh = _ST["data"] and time.time() - _ST["t"] < 3600
        if _ST["building"] or (fresh and not force):
            return
        _ST["building"] = True

    def work():
        try:
            _ST.update(data=stocks.get_stocks(), error=None, t=time.time())
        except Exception as exc:  # noqa: BLE001
            log.exception("stock build failed")
            _ST["error"] = str(exc)
        finally:
            _ST["building"] = False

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
            sig = {k: sig[k] for k in ("signal", "prob_up", "edge", "few_data")}
    return {**q, "label": stocks.STOCKS[t], "model": sig,
            "model_horizon": stocks.HORIZON, "disclaimer": DISCLAIMER}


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
    return FileResponse(HERE / name, media_type=kind)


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


@app.get("/portfolio.js")
def portfolio_js():
    return page("portfolio.js", "text/javascript")


@app.get("/style.css")
def css():
    return page("style.css", "text/css")


@app.get("/app.js")
def js():
    return page("app.js", "text/javascript")
