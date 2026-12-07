"""Volatile stocks ranked by past behaviour on market sell-off days.

Educational, not financial advice. This is HISTORY, not a forecast: a stock that rose
in past sell-offs can still fall in the next one.
stress_ret_pct = average daily return (%) on days SPY fell more than 1%, last 2 years.
"""
import numpy as np
import pandas as pd

UNIVERSE = ["TSLA", "NVDA", "AMD", "PLTR", "SMCI", "COIN", "MARA", "RIOT",
            "UPST", "GME", "LMT", "NOC", "RTX", "XOM", "OXY", "GDX",
            "UAL", "CCL", "JETS", "SQQQ", "VXX", "GLD"]


def rank_movers(prices: pd.DataFrame, top_n: int = 5, min_vol: float = 0.35,
                drop: float = -0.01) -> dict:
    """prices: daily closes, one column per ticker, must include SPY."""
    rets = prices.pct_change().dropna(how="all")
    stress = rets["SPY"] < drop
    table = pd.DataFrame({
        "vol": rets.std() * np.sqrt(252),
        "stress_ret_pct": rets[stress].mean() * 100,
    }).drop(index="SPY").dropna().round(2)
    table = table[table["vol"] >= min_vol].sort_values("stress_ret_pct", ascending=False)

    def rows(d):
        return [{"ticker": t, "vol": float(r.vol), "stress_ret_pct": float(r.stress_ret_pct)}
                for t, r in d.iterrows()]

    return {
        "stress_days": int(stress.sum()),
        "rise": rows(table.head(top_n)),
        "fall": rows(table.tail(top_n).iloc[::-1]),   # worst first
    }


def get_movers(ttl: int = 21600) -> dict:
    """Download the universe (cached 6 h) and rank it."""
    import data
    def build():
        px = data.fetch_prices(UNIVERSE + ["SPY"], period="2y")["Close"]
        return rank_movers(px)
    return data._cached("movers", ttl, build)
