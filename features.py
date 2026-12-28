"""Turns the raw monthly table into model features, with no look-ahead bias.

Educational project, not financial advice.

Factor groups:
  supply / demand  -> mom6 (6-month price momentum), vol_trend (volume vs 12-month average)
  economy          -> curve (10y-2y), infl (CPI year over year), d_unr (unemployment change, 6m)
  sentiment        -> vix
  monetary policy  -> d_ff (Fed funds change, 6m)

Candidate factors (kept only if they help on 2013-2023, see select_features):
  vrp   variance risk premium: VIX^2/12 minus SPY's realised variance in the month
        (Bollerslev, Tauchen & Zhou 2009: a high premium has preceded higher returns)
  baa   Baa corporate bond yield minus 10y Treasury (credit stress, cycle fragility)
  ma10  SPY versus its 10-month average (trend; catches declines near cycle peaks)
These three are market prices known at month end, so they are not lagged.
News shocks (war, pandemic) have no clean monthly history, so they are NOT model
features: they drive the live alerts in news.py instead.

Look-ahead rule: Fed funds, CPI and unemployment are published with a delay, so they
are shifted by 1 month. Prices, VIX and yields are known the same day and are not.
The running month is used only to score today, never as a training outcome.
"""
import pandas as pd


FEATURES = ["mom6", "vol_trend", "vix", "curve", "d_ff", "infl", "d_unr"]
CANDIDATES = ["vrp", "baa", "ma10"]
# Result of select_features measured by the live site on 2026-12-24 (real data).
# baa was chosen on 2013-2023 but made the 2024-2026 check WORSE (Brier 0.2291 vs
# 0.2218), so no candidate is used live. Recomputing took ~13 minutes on the free
# server; set RESELECT=1 to run it again.
SELECTION_RESULT = {
    "added": [], "chosen_on_2013_2023": ["baa"], "tried": CANDIDATES,
    "steps": [{"set": "base", "brier": 0.2285}, {"try": "vrp", "brier": 0.2332},
              {"try": "baa", "brier": 0.2245}, {"try": "ma10", "brier": 0.2291},
              {"try": "baa+vrp", "brier": 0.2291}, {"try": "baa+ma10", "brier": 0.2256}],
    "with": {"selection": {"months": 119, "accuracy": 0.672, "brier": 0.2245},
             "holdout": {"months": 35, "accuracy": 0.657, "brier": 0.2291}},
    "without": {"selection": {"months": 119, "accuracy": 0.664, "brier": 0.2285},
                "holdout": {"months": 35, "accuracy": 0.657, "brier": 0.2218}},
    "verdict": "rejected_on_holdout",
}


def build_features(df: pd.DataFrame, cols=None):
    """Return (X, y, next_ret, latest).

    X, y, next_ret: aligned training rows (month t features -> month t+1 outcome).
    latest: the most recent feature row, to score the coming month.
    """
    feat = pd.DataFrame(index=df.index)

    # price features (no lag)
    feat["mom6"] = df["close"].pct_change(6)
    feat["vol_trend"] = df["volume"] / df["volume"].rolling(12).mean() - 1
    feat["vrp"] = df["vix"] ** 2 / 12 - df["rv"]
    feat["baa"] = df["baa"]
    feat["vix"] = df["vix"]          # market prices, known the same day: no lag
    feat["curve"] = df["curve"]
    feat["ma10"] = df["close"] / df["close"].rolling(10).mean() - 1

    # macro features (1-month publication lag)
    macro = pd.DataFrame(index=df.index)
    macro["d_ff"] = df["fedfunds"] - df["fedfunds"].shift(6)
    macro["infl"] = df["cpi"].pct_change(12)
    macro["d_unr"] = df["unrate"] - df["unrate"].shift(6)
    feat = feat.join(macro.shift(1))

    cols = list(cols or FEATURES)
    feat = feat[cols]
    latest = feat.dropna().iloc[[-1]]

    next_ret = df["close"].pct_change().shift(-1).rename("next_ret")
    if df.attrs.get("partial"):
        next_ret.iloc[-2] = float("nan")   # the running month has no final result yet
    data = feat.join(next_ret).dropna()
    y = (data["next_ret"] > 0).astype(int).rename("up")
    return data[cols], y, data["next_ret"], latest
