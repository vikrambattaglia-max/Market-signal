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
        random_state=42, n_jobs=-1,
    )


MODELS = {"logistic": make_logit, "forest": make_forest}


def walk_forward(X: pd.DataFrame, y: pd.Series, factory, retrain_every: int = 1,
                 min_train: int = MIN_TRAIN) -> pd.Series:
    """Out-of-sample P(up next month) for every month after the warm-up window."""
    probs = pd.Series(np.nan, index=X.index, name="prob")
    model = None
    for k, i in enumerate(range(min_train, len(X))):
        if model is None or k % retrain_every == 0:
            model = factory().fit(X.iloc[:i], y.iloc[:i])
        probs.iloc[i] = model.predict_proba(X.iloc[[i]])[0, 1]
    return probs


def compare_models(X, y, forest_retrain_every: int = 6) -> dict:
    """Walk-forward probabilities for both models (forest retrains less often: speed)."""
    return {
        "logistic": walk_forward(X, y, make_logit, retrain_every=1),
        "forest": walk_forward(X, y, make_forest, retrain_every=forest_retrain_every),
    }


def accuracy_report(y: pd.Series, probs: pd.Series) -> dict:
    """Honest out-of-sample metrics. Compare accuracy with the 'always up' baseline."""
    p = probs.dropna()
    actual = y.loc[p.index]
    pred = (p > 0.5).astype(int)
    return {
        "months": int(len(p)),
        "accuracy": round(float((pred == actual).mean()), 3),
        "baseline_always_up": round(float(actual.mean()), 3),
        "brier": round(float(((p - actual) ** 2).mean()), 4),  # lower is better; 0.25 = coin flip
    }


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
