"""Per-prediction explanations ("top reasons") with SHAP, for the tree pipelines in model.py.

Works for pipelines shaped features? > preprocessor > [smote] > classifier with a tree classifier
(RandomForest, XGBoost). Calibrated models (CalibratedClassifierCV) average several pipelines, so they are not
explained; Explainer.maybe() returns None for them and the API answers without reasons.
"""
import numpy as np
import pandas as pd


class Explainer:
    def __init__(self, pipeline):
        import shap  # optional dependency: only needed when explanations are served

        steps = pipeline.named_steps
        self.features = steps.get("features")
        self.pre = steps["preprocessor"]
        classifier = steps["classifier"]
        self.tree = shap.TreeExplainer(classifier)
        self.numeric = list(self.pre.transformers_[0][2])
        self.names = [n.split("__", 1)[1] for n in self.pre.get_feature_names_out()]
        # TreeExplainer explains the model's raw output: a probability for scikit-learn trees and forests,
        # log-odds for XGBoost. Report the unit so the numbers are not misread.
        self.units = "log-odds" if type(classifier).__module__.startswith("xgboost") else "probability"

    @classmethod
    def maybe(cls, pipeline):
        """An Explainer, or None when shap is missing or the model is not a supported pipeline."""
        try:
            return cls(pipeline)
        except (ImportError, AttributeError, KeyError, TypeError, ValueError):
            return None

    def top_reasons(self, X: pd.DataFrame, k: int = 3) -> list[list[dict]]:
        """For each row, the k features that moved the prediction most (by |SHAP|).

        `value` is shown in physical units (engineered features included); `contribution` is the SHAP value,
        positive = pushes towards failure.
        """
        Xf = self.features.transform(X) if self.features is not None else X
        Xt = self.pre.transform(Xf)
        Xt = Xt.toarray() if hasattr(Xt, "toarray") else np.asarray(Xt)
        values = self.tree.shap_values(Xt)
        if isinstance(values, list):  # older shap: one array per class
            values = values[1]
        values = np.asarray(values)
        if values.ndim == 3:  # (rows, features, classes)
            values = values[..., 1]
        shown = np.hstack([Xf[self.numeric].to_numpy(dtype=float), Xt[:, len(self.numeric):]])

        reasons = []
        for row_values, row_shown in zip(values, shown):
            top = np.argsort(-np.abs(row_values))[:k]
            reasons.append([{"feature": self.names[j], "value": float(row_shown[j]),
                             "contribution": float(row_values[j])} for j in top])
        return reasons
