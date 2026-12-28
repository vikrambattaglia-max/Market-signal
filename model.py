"""Models and walk-forward training (educational, not financial advice).

Two models are compared on purpose:
  - logistic regression: simple, hard to overfit, easy to explain (the baseline)
  - random forest: can capture non-linear effects, but overfits more easily
Walk-forward means: at each month the model is trained ONLY on earlier months,
then predicts the next one. This mimics real use and avoids peeking at the future.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MIN_TRAIN = 120  # first 10 years are only used for training


def make_logit():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))


def make_forest():
    # shallow trees + big leaves = deliberate brake against overfitting
    return RandomForestClassifier(
        n_estimators=300, max_depth=4, min_samples_leaf=10,
        random_state=42, n_jobs=1,   # the server has a fraction of one CPU
    )


MODELS = {"logistic": make_logit, "forest": make_forest}


def walk_forward(X: pd.DataFrame, y: pd.Series, factory, retrain_every: int = 1,
                 min_train: int = MIN_TRAIN) -> pd.Series:
    """Out-of-sample P(up next month) for every month after the warm-up window."""
    probs = pd.Series(np.nan, index=X.index, name="prob")
    for i in range(min_train, len(X), retrain_every):
        model = factory().fit(X.iloc[:i], y.iloc[:i])
        block = slice(i, i + retrain_every)     # one call per block: same numbers, much faster
        probs.iloc[block] = model.predict_proba(X.iloc[block])[:, 1]
    return probs


RETRAIN_EVERY = {"logistic": 1, "forest": 6}   # the forest retrains less often: speed


def walk(X, y, name: str) -> pd.Series:
    """Walk-forward probabilities for one model."""
    return walk_forward(X, y, MODELS[name], retrain_every=RETRAIN_EVERY[name])


def known_base(y: pd.Series) -> pd.Series:
    """Share of up months known at each date (past outcomes only)."""
    return y.expanding().mean().shift(1)


def accuracy_report(y: pd.Series, probs: pd.Series) -> dict:
    """Out-of-sample metrics of the signal the site really shows: UP when the
    probability is at least the base rate known at that date (see to_signal)."""
    p = probs.dropna()
    actual = y.loc[p.index]
    base = known_base(y).loc[p.index]
    pred = (p >= base).astype(int)
    rec = [float((pred[actual == k] == k).mean()) for k in (0, 1) if (actual == k).any()]
    return {
        "months": int(len(p)),
        "accuracy": round(float((pred == actual).mean()), 3),
        "baseline_always_up": round(float(actual.mean()), 3),
        "balanced_accuracy": round(float(np.mean(rec)), 3),       # 0.5 = chance
        "brier": round(float(((p - actual) ** 2).mean()), 4),     # lower is better
        "brier_base": round(float(((base - actual) ** 2).mean()), 4),  # always saying the base rate
    }


SELECT_END = "2023-12-31"     # factor choice uses only months up to here
HOLDOUT_FROM = "2024-01-01"   # never used for any choice


def select_features(df, base, candidates, build):
    """Greedy forward selection on the logistic model, judged ONLY on 2013-2023
    out-of-sample months (Brier score, lower = better). Returns (chosen, log)."""
    def brier(cols):
        X, y, _, _ = build(df, cols)
        p = walk_forward(X, y, make_logit).loc[:SELECT_END].dropna()
        return float(((p - y.loc[p.index]) ** 2).mean()), len(p)

    chosen, (best, n) = list(base), brier(base)
    steps = [{"set": "base", "brier": round(best, 4), "months": n}]
    left = list(candidates)
    while left:
        scores = {c: brier(chosen + [c]) for c in left}
        for c, (b, m) in scores.items():
            steps.append({"try": c, "with": list(chosen[len(base):]), "brier": round(b, 4), "months": m})
        c = min(scores, key=lambda k: scores[k][0])
        if scores[c][0] >= best:
            break
        best = scores[c][0]
        chosen.append(c)
        left.remove(c)
    return chosen, steps


def split_report(y, probs) -> dict:
    """Metrics on the selection years and on the hold-out separately."""
    return {"selection": accuracy_report(y, probs.loc[:SELECT_END]),
            "holdout": accuracy_report(y, probs.loc[HOLDOUT_FROM:])}


def predict_latest(X, y, latest, name: str = "logistic") -> float:
    """Train on all history and score the most recent month."""
    model = MODELS[name]().fit(X, y)
    return float(model.predict_proba(latest)[0, 1])


NEWS_MARGIN = 0.05  # only for news alerts: how far from the base rate counts as "clear"


def thresholds(base_rate: float, margin: float = NEWS_MARGIN) -> tuple[float, float]:
    """Cut-offs around the base rate (used by the news check)."""
    return base_rate + margin, base_rate - margin


def to_signal(p: float, base_rate: float) -> str:
    """Always UP or DOWN, never 'stay out'.

    SPY rises in ~60-65% of months, so comparing with 50% would say UP almost always.
    UP means: the model is MORE optimistic than the usual share of up months.
    """
    return "UP" if p >= base_rate else "DOWN"
