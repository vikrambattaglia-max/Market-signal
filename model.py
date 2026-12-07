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
        n_estimators=150, max_depth=4, min_samples_leaf=10,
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


def compare_models(X, y, forest_retrain_every: int = 12) -> dict:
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


def to_signal(p: float, buy: float = 0.60, short: float = 0.40) -> str:
    return "BUY" if p > buy else "SHORT" if p < short else "STAY OUT"
