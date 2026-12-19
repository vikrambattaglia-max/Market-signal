"""Honest backtest: strategy vs buy and hold (educational, not financial advice).

Signal rule: BUY if P(up) beats the base rate (share of up months seen SO FAR) by a
margin, SHORT if it is clearly below it, otherwise stay out (see model.thresholds).
Costs: a small fee is charged every time the position changes (default 5 bps = 0.05%).
Not included: taxes, short-borrow fees, slippage, dividends timing. Real results are worse.
"""
import numpy as np
import pandas as pd

import model


def signals(probs: pd.Series, base: pd.Series, margin: float = model.MARGIN) -> pd.Series:
    """base: base rate known at each month (past months only, no look-ahead)."""
    cuts = [model.thresholds(b, margin) for b in base.loc[probs.index]]
    buy = np.array([c[0] for c in cuts])
    short = np.array([c[1] for c in cuts])
    s = np.where(probs.values > buy, 1, np.where(probs.values < short, -1, 0))
    return pd.Series(s, index=probs.index, name="signal")


def max_drawdown(equity: pd.Series) -> float:
    """Worst peak-to-trough fall, as a negative fraction (-0.35 = -35%)."""
    return float((equity / equity.cummax() - 1).min())


def _stats(returns: pd.Series) -> dict:
    equity = (1 + returns).cumprod()
    years = len(returns) / 12
    total = float(equity.iloc[-1] - 1)
    vol = float(returns.std() * np.sqrt(12))
    ann = float(equity.iloc[-1] ** (1 / years) - 1) if years > 0 else 0.0
    return {
        "total_return": round(total, 3),
        "annual_return": round(ann, 3),
        "annual_volatility": round(vol, 3),
        "sharpe": round(float(returns.mean() / returns.std() * np.sqrt(12)), 2) if returns.std() > 0 else None,
        "max_drawdown": round(max_drawdown(equity), 3),
    }


def luck_check(sig: pd.Series, next_ret: pd.Series, n: int = 500, seed: int = 0) -> float:
    """Share of random strategies (same signals, shuffled in time) that beat the real one.

    Close to 0 = the real strategy is hard to explain by luck. Around 0.5 or more = luck.
    """
    rng = np.random.default_rng(seed)
    r, s = next_ret.values, sig.values
    real = np.sum(np.log1p(s * r))
    beats = sum(np.sum(np.log1p(rng.permutation(s) * r)) >= real for _ in range(n))
    return round(float(beats) / n, 3)


def run_backtest(probs: pd.Series, next_ret: pd.Series, base: pd.Series,
                 margin: float = model.MARGIN, cost_bps: float = 5.0) -> dict:
    p = probs.dropna()
    r = next_ret.loc[p.index]
    sig = signals(p, base, margin)

    trades = sig.diff().abs().fillna(sig.abs())            # position changes
    strat = sig * r - trades * cost_bps / 10_000
    strat.name = "strategy"

    active = sig != 0
    equity_s = (1 + strat).cumprod()
    equity_b = (1 + r).cumprod()

    out = {
        "period": f"{p.index[0].strftime('%Y-%m')} to {p.index[-1].strftime('%Y-%m')}",
        "months": int(len(p)),
        "months_in_market": int(active.sum()),
        "hit_rate": round(float((strat[active] > 0).mean()), 3) if active.any() else None,
        "strategy": _stats(strat),
        "buy_hold": _stats(r),
        "luck_check": luck_check(sig, r),
        "series": {
            "dates": [d.strftime("%Y-%m") for d in p.index],
            "strategy": [round(float(v), 4) for v in equity_s],
            "buy_hold": [round(float(v), 4) for v in equity_b],
            "drawdown_strategy": [round(float(v), 4) for v in (equity_s / equity_s.cummax() - 1)],
            "drawdown_buy_hold": [round(float(v), 4) for v in (equity_b / equity_b.cummax() - 1)],
        },
    }
    out["verdict"] = verdict(out)
    return out


def verdict(res: dict) -> str:
    """Plain-language summary that never oversells."""
    s, b = res["strategy"], res["buy_hold"]
    if s["total_return"] < b["total_return"]:
        beat = "The strategy earned LESS than simply holding the index."
    else:
        beat = "The strategy earned more than holding in this backtest, which often does not repeat live."
    dd = ("Its worst drawdown was smaller." if s["max_drawdown"] > b["max_drawdown"]
          else "Its worst drawdown was not smaller.")
    luck = ("Many random strategies did as well, so luck cannot be ruled out."
            if res["luck_check"] > 0.2 else "Few random strategies did as well.")
    return f"{beat} {dd} {luck}"
