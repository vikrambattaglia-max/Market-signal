"""Turns the raw monthly table into model features, with no look-ahead bias.

Educational project, not financial advice.

Factor groups:
  supply / demand  -> mom6 (6-month price momentum), vol_trend (volume vs 12-month average)
  economy          -> curve (10y-2y), infl (CPI year over year), d_unr (unemployment change, 6m)
  sentiment        -> vix
  monetary policy  -> d_ff (Fed funds change, 6m)
  market cycle     -> oppen (Oppenheimer fragility score, 0 to 1, see oppenheimer.py)
News shocks (war, pandemic) have no clean monthly history, so they are NOT model
features: they drive the live alerts in news.py instead.

Look-ahead rule: macro series are published with a delay, so every macro feature
is shifted by 1 month. Price features are known at month end and are not shifted.
"""
import pandas as pd

import oppenheimer

FEATURES = ["mom6", "vol_trend", "vix", "curve", "d_ff", "infl", "d_unr", "oppen"]


def build_features(df: pd.DataFrame):
    """Return (X, y, next_ret, latest).

    X, y, next_ret: aligned training rows (month t features -> month t+1 outcome).
    latest: the most recent feature row, to score the coming month.
    """
    feat = pd.DataFrame(index=df.index)

    # price features (no lag)
    feat["mom6"] = df["close"].pct_change(6)
    feat["vol_trend"] = df["volume"] / df["volume"].rolling(12).mean() - 1

    # macro features (1-month publication lag)
    macro = pd.DataFrame(index=df.index)
    macro["vix"] = df["vix"]
    macro["curve"] = df["curve"]
    macro["d_ff"] = df["fedfunds"] - df["fedfunds"].shift(6)
    macro["infl"] = df["cpi"].pct_change(12)
    macro["d_unr"] = df["unrate"] - df["unrate"].shift(6)
    macro["oppen"] = oppenheimer.score(df)
    feat = feat.join(macro.shift(1))

    feat = feat[FEATURES]
    latest = feat.dropna().iloc[[-1]]

    next_ret = df["close"].pct_change().shift(-1).rename("next_ret")
    data = feat.join(next_ret).dropna()
    y = (data["next_ret"] > 0).astype(int).rename("up")
    return data[FEATURES], y, data["next_ret"], latest
