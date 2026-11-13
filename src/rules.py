"""Physics-rule baselines: do we need machine learning at all?

The AI4I documentation defines three failure modes as rules on the sensors, and they reproduce the dataset
labels on all 10,000 rows:
    HDF  heat dissipation: process - air temperature < 8.6 K and rotational speed < 1380 rpm
    PWF  power: torque x angular speed outside [3500, 9000] W
    OSF  overstrain: tool wear x torque above 11,000 / 12,000 / 13,000 min*Nm for L / M / H machines
TWF (tool replaced or failing at a random wear between 200 and 240 min) and RNF (0.1% random) have no rule.

The estimators below are scikit-learn compatible, so train.py treats them like any other model (CV, cost-based
threshold, bootstrap CIs, MLflow registry, serving).
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone

from src.features import add_features

HDF_TEMP_DIFF, HDF_SPEED = 8.6, 1380
PWF_MIN, PWF_MAX = 3500, 9000
TWF_WINDOW = (200, 240)


def rule_flags(X: pd.DataFrame) -> pd.DataFrame:
    """One 0/1 column per rule-based failure mode."""
    f = add_features(X)
    return pd.DataFrame({
        "HDF": (f["Temp diff"] < HDF_TEMP_DIFF) & (f["Rotational speed"] < HDF_SPEED),
        "PWF": (f["Power"] < PWF_MIN) | (f["Power"] > PWF_MAX),
        "OSF": f["Strain ratio"] > 1,
    }, index=X.index).astype(int)


class PhysicsRules(ClassifierMixin, BaseEstimator):
    """Flags a failure when any documented rule fires. Learns nothing from data.

    tool_wear_window=True also flags every cycle with tool wear in the TWF window, the only way a rule can
    catch tool failures; it shows what that costs in false alarms.
    """

    def __init__(self, tool_wear_window: bool = False):
        self.tool_wear_window = tool_wear_window

    def fit(self, X, y=None):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        hit = rule_flags(X).any(axis=1).to_numpy()
        if self.tool_wear_window:
            hit = hit | X["Tool wear"].between(*TWF_WINDOW).to_numpy()  # not |=: pandas 3 arrays are read-only
        p = hit.astype(float)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class RulesThenModel(ClassifierMixin, BaseEstimator):
    """Hybrid: probability 1 where a rule fires, otherwise the ML model's probability.

    The ML model is trained only on rows no rule explains, so it spends its capacity on what the rules
    cannot see (tool wear failures, unexplained failures) instead of re-learning known physics.
    """

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        y = np.asarray(y)
        rest = ~rule_flags(X).any(axis=1).to_numpy()
        self.estimator_ = clone(self.estimator).fit(X[rest], y[rest])
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = self.estimator_.predict_proba(X)[:, 1]
        p = np.where(rule_flags(X).any(axis=1).to_numpy(), 1.0, p)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
