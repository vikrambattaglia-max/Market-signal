"""Live news alerts (educational, not financial advice).

Reads a news RSS feed, flags shock headlines (war, pandemic, rates) by keyword and
attaches the historical tendency of markets for that kind of event. Each alert is
then checked against the macro model: it can CONFIRM or CONFLICT with it.
Keyword matching is crude: it can misread headlines. Treat alerts as prompts to look closer.
"""
import re
import time
import xml.etree.ElementTree as ET

import requests

FEED = "https://feeds.bbci.co.uk/news/world/rss.xml"

PLAYBOOK = {
    "war": {
        "keywords": ["invasion", "invades", "airstrike", "air strike", "missile",
                     "declares war", "troops", "military strike", "shelling"],
        "long": ["GLD", "ITA", "USO", "TLT"], "short": ["SPY"], "risk_off": True,
        "note": "Safe-haven, defense and energy have tended to rise; stocks often dip first, then partly recover.",
    },
    "pandemic": {
        "keywords": ["outbreak", "pandemic", "lockdown", "quarantine"],
        "long": ["TLT", "GLD"], "short": ["SPY", "JETS"], "risk_off": True,
        "note": "Travel and broad equities have tended to fall; bonds and gold to rise.",
    },
    "rates": {
        "keywords": ["rate cut", "rate hike", "central bank raises", "central bank cuts"],
        "long": [], "short": [], "risk_off": False,
        "note": "The direction depends on the surprise versus expectations.",
    },
}

_PATTERNS = {
    name: re.compile(r"\b(" + "|".join(re.escape(k) for k in p["keywords"]) + ")", re.I)
    for name, p in PLAYBOOK.items()
}
_cache = {"t": 0.0, "alerts": []}


def classify(title: str):
    """Return the event type for a headline, or None."""
    for name, pattern in _PATTERNS.items():
        if pattern.search(title):
            return name
    return None


def confirm(prob_up: float, risk_off: bool, base_rate: float = 0.62) -> dict:
    """Does the macro model agree with a risk-off event? Judged against the base rate."""
    import model
    buy, short = model.thresholds(base_rate)
    if not risk_off:
        return {"status": "INFO", "text": "Macro model: informational only for this event type."}
    if prob_up < short:
        return {"status": "CONFIRMED", "text": "Macro factors are also bearish: the cautious view has more support."}
    if prob_up > buy:
        return {"status": "CONFLICT", "text": "Macro factors are bullish: be careful with bearish bets."}
    return {"status": "NEUTRAL", "text": "Macro factors give no clear confirmation."}


def parse_feed(xml_bytes: bytes) -> list:
    """Alerts found in an RSS document (pure function, easy to test)."""
    alerts = []
    for item in ET.fromstring(xml_bytes).iter("item"):
        title = (item.findtext("title") or "").strip()
        event = classify(title)
        if event:
            p = PLAYBOOK[event]
            alerts.append({
                "title": title, "link": item.findtext("link"), "event": event,
                "risk_off": p["risk_off"], "note": p["note"],
                "long": p["long"], "short": p["short"],
            })
    return alerts


def get_alerts(prob_up: float | None = None, ttl: int = 60, base_rate: float = 0.62) -> list:
    """Fetch (cached 60 s) and, if the macro probability is known, add the confirmation."""
    if time.time() - _cache["t"] > ttl:
        r = requests.get(FEED, timeout=10)
        r.raise_for_status()
        _cache.update(t=time.time(), alerts=parse_feed(r.content))
    out = []
    for a in _cache["alerts"]:
        a = dict(a)
        if prob_up is not None:
            a["macro_check"] = confirm(prob_up, a["risk_off"], base_rate)
        out.append(a)
    return out
