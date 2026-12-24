"""Oppenheimer cycle factor (educational, not financial advice).

A bull/bear fragility score, based on the scheme in "The Long Good Buy" (P. Oppenheimer)
and on the fixed thresholds of the report "Il ciclo di Oppenheimer", December 2026.
It is NOT Goldman's own indicator, which is not public in real time.

Each component gives 2 points (red), 1 (orange) or 0. The report also scores Shiller's
CAPE and the ISM index: they are left out because no free, reliable source with the full
history the model needs was found. A high score means a fragile, late cycle, not a date.
"""
import pandas as pd

# name: (red threshold, orange threshold, True if LOW values are the risky ones)
RULES = {
    "curve": (0.50, 1.25, True),        # 10y-2y, percentage points
    "unrate": (4.5, 6.0, True),         # %
    "core_pce": (3.5, 2.5, False),      # % year over year
}
MAX_POINTS = 2 * len(RULES)


def points(s: pd.Series, red: float, orange: float, low_is_risky: bool) -> pd.Series:
    if low_is_risky:
        p = (s < red).astype(float) + (s <= orange)
    else:
        p = (s > red).astype(float) + (s >= orange)
    return p.where(s.notna())           # missing data stays missing, never 0 points


def components(df: pd.DataFrame) -> pd.DataFrame:
    """Raw values, month by month. Core PCE comes out later than the other series,
    so it gets one extra month of delay (features.py adds the usual one)."""
    return pd.DataFrame({
        "curve": df["curve"],
        "unrate": df["unrate"],
        "core_pce": (df["pce_core"].pct_change(12) * 100).shift(1),
    })


def score(df: pd.DataFrame) -> pd.Series:
    """0 = no warning light on, 1 = all red."""
    c = components(df)
    pts = pd.DataFrame({k: points(c[k], *r) for k, r in RULES.items()})
    return pts.sum(axis=1, skipna=False) / MAX_POINTS


def snapshot(df: pd.DataFrame) -> dict:
    """The values behind the latest score, with the same delay the model sees."""
    c = components(df).shift(1).dropna().iloc[[-1]]
    parts = {k: {"value": round(float(c[k].iloc[0]), 2),
                 "points": int(points(c[k], *r).iloc[0])} for k, r in RULES.items()}
    return {"points": sum(p["points"] for p in parts.values()), "max": MAX_POINTS, "parts": parts}
