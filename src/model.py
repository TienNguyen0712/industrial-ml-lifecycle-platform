"""Model pipelines and the MLflow pyfunc wrapper used for serving."""
import mlflow.pyfunc
import numpy as np
import pandas as pd
import xgboost as xgb
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.data import INPUT_COLUMNS, NUMERIC_INPUTS
from src.features import ENGINEERED, add_features
from src.rules import PhysicsRules, RulesThenModel

SEED = 42


def _pipeline(clf, engineered: bool, smote: bool) -> ImbPipeline:
    numeric = NUMERIC_INPUTS + (ENGINEERED if engineered else [])
    steps = []
    if engineered:
        steps.append(("features", FunctionTransformer(add_features)))
    steps.append(("preprocessor", ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["Type"]),
    ])))
    if smote:
        steps.append(("smote", SMOTE(random_state=SEED)))
    steps.append(("classifier", clf))
    return ImbPipeline(steps)


# name -> factory returning an unfitted pipeline that takes raw sensor columns
MODELS = {
    # Highest PR-AUC (~0.89) but no cost advantage over tree_eng or the rules: see README "Do we need ML?"
    "rf_eng": lambda: _pipeline(
        RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1), True, False),
    "xgb_eng": lambda: _pipeline(
        xgb.XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=-1), True, False),
    # Notebook 02 setup, kept as a baseline for comparison
    "xgb_raw_smote": lambda: _pipeline(
        xgb.XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=-1), False, True),
    # "Do we need ML?" baselines (src/rules.py)
    "rules": lambda: PhysicsRules(),                          # documented physics only, no learning
    "rules_twf": lambda: PhysicsRules(tool_wear_window=True),  # + flag the whole tool-wear window
    "rules_rf": lambda: RulesThenModel(MODELS["rf_eng"]()),    # rules first, RF for what they miss
    # Readable model that has to discover the thresholds itself (no access to the documented rules)
    "tree_eng": lambda: _pipeline(DecisionTreeClassifier(max_depth=5, random_state=SEED), True, False),
}


class FailureModel(mlflow.pyfunc.PythonModel):
    """Takes raw sensor readings, returns failure probability and a thresholded prediction."""

    def __init__(self, pipeline, threshold: float):
        self.pipeline = pipeline
        self.threshold = float(threshold)

    # No type hints here on purpose: MLflow 3 would infer a schema from them, while
    # train.py logs an explicit signature built from real data.
    def predict(self, context, model_input, params=None):
        X = pd.DataFrame(model_input)[INPUT_COLUMNS].copy()
        X[NUMERIC_INPUTS] = X[NUMERIC_INPUTS].astype("float64")
        proba = self.pipeline.predict_proba(X)[:, 1]
        return pd.DataFrame({
            "failure_probability": proba,
            "failure_prediction": (proba >= self.threshold).astype(np.int64),
        })
