"""Train, evaluate and log a machine-failure model to MLflow.

Examples (run from the project root):
    python -m src.train --model rf_eng --alias champion
    python -m src.train --model rf_eng --calibration isotonic
    python -m src.train --model xgb_raw_smote               # notebook 02 baseline, for comparison
    python -m src.train --model rf_eng --cost-fn 50         # a missed failure costs 50 inspections
    python -m src.train --model rf_eng --split time --no-register   # train on the past, test on the future

Decision rule: flag a failure when probability >= threshold. By default the threshold minimises the
expected business cost (see CostMatrix in evaluation.py) on 5-fold out-of-fold predictions of the
training set; --threshold-objective f1 keeps the old F1-optimal rule. The test set is scored once per
run, after model and threshold are fixed, and reported with bootstrap 95% confidence intervals.
"""
import argparse
import os
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import imblearn
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import sklearn
import xgboost
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import ConfusionMatrixDisplay, average_precision_score, precision_recall_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.data import SPLITS, SUBTYPES, load_data, train_test
from src.evaluation import (CostMatrix, best_f1_threshold, bootstrap_ci, expected_cost, min_cost_threshold,
                        plot_cost_curve, plot_reliability, scores)
from src.model import MODELS, SEED, FailureModel

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
EXPERIMENT = "machine-failure"
REGISTERED_MODEL = "machine-failure-classifier"


def setup_mlflow():
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        # MLFLOW_ARTIFACT_LOCATION lets tests and CI write artifacts to a temp folder instead of mlartifacts/
        artifact_location = os.environ.get("MLFLOW_ARTIFACT_LOCATION", (ROOT / "mlartifacts").as_uri())
        mlflow.create_experiment(EXPERIMENT, artifact_location=artifact_location)
    mlflow.set_experiment(EXPERIMENT)


def log_failure_model(wrapped: FailureModel, example: pd.DataFrame, register: bool):
    """Log a FailureModel to the active run (and register it). Used by train.py and retrain.py."""
    return mlflow.pyfunc.log_model(
        name="model",
        python_model=wrapped,
        # The pickle refers to src.model.FailureModel and src.features.add_features. MLflow copies this
        # folder to <model>/code/src and puts <model>/code on sys.path when loading, so `src.*` resolves.
        code_paths=[str(ROOT / "src")],
        signature=infer_signature(example, wrapped.predict(None, example)),
        input_example=example,
        pip_requirements=[
            f"mlflow=={mlflow.__version__}",
            f"scikit-learn=={sklearn.__version__}",
            f"imbalanced-learn=={imblearn.__version__}",
            f"xgboost=={xgboost.__version__}",
            f"pandas=={pd.__version__}",
            f"numpy=={np.__version__}",
        ],
        registered_model_name=REGISTERED_MODEL if register else None,
    )


def build_estimator(name: str, calibration: str):
    """Returns (estimator to fit, inner pipeline for logging params).

    With calibration, CalibratedClassifierCV fits the pipeline on 4/5 of the data and the calibrator
    (Platt 'sigmoid' or 'isotonic') on the held-out 1/5, five times, and averages the five models.
    """
    pipeline = MODELS[name]()
    if calibration == "none":
        return pipeline, pipeline
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    return CalibratedClassifierCV(pipeline, method=calibration, cv=cv), pipeline


def recall_by_subtype(df_test, pred):
    rows = []
    fails = df_test["Machine failure"] == 1
    for st in SUBTYPES + ["none"]:
        mask = fails & ((df_test[SUBTYPES].sum(axis=1) == 0) if st == "none" else (df_test[st] == 1))
        n = int(mask.sum())
        rows.append({"failure_type": st, "count": n, "detected": int(pred[mask.to_numpy()].sum()),
                     "recall": float(pred[mask.to_numpy()].mean()) if n else np.nan})
    return pd.DataFrame(rows)


def plot_test_evaluation(y_test, proba, threshold, out_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, proba >= threshold, display_labels=["Normal", "Failure"],
        cmap="Blues", colorbar=False, ax=axes[0])
    axes[0].set_title(f"Test confusion matrix (threshold {threshold:.3f})")
    p, r, _ = precision_recall_curve(y_test, proba)
    axes[1].plot(r, p, label=f"AP = {average_precision_score(y_test, proba):.3f}")
    axes[1].axhline(np.mean(y_test), color="gray", ls=":", label="No skill")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Test precision-recall")
    axes[1].legend(loc="lower left")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    path = out_dir / "test_evaluation.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def plot_calibration_and_cost(y_train, oof, y_test, proba_test, cost, thresholds: dict, out_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    plot_reliability(y_train, oof, axes[0], "Train OOF")
    plot_reliability(y_test, proba_test, axes[0], "Test")
    plot_cost_curve(y_train, oof, cost, axes[1], "Train OOF", marks=thresholds)
    fig.tight_layout()
    path = out_dir / "calibration_cost.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=sorted(MODELS), default="tree_eng")
    ap.add_argument("--calibration", choices=["none", "sigmoid", "isotonic"], default="none",
                    help="post-hoc probability calibration (CalibratedClassifierCV, 5 folds)")
    ap.add_argument("--split", choices=SPLITS, default="random",
                    help="random: stratified 80/20; time: first 80%% of rows train, last 20%% test")
    ap.add_argument("--threshold-objective", choices=["cost", "f1"], default="cost")
    ap.add_argument("--cost-fn", type=float, default=CostMatrix.fn,
                    help="cost of a missed failure, in units of one inspection (default %(default)s)")
    ap.add_argument("--cost-fp", type=float, default=CostMatrix.fp,
                    help="cost of an alarm / inspection (default %(default)s)")
    ap.add_argument("--n-boot", type=int, default=1000, help="bootstrap replicates for test CIs")
    ap.add_argument("--no-register", action="store_true", help="log the run without registering the model")
    ap.add_argument("--alias", help="registry alias to point at the new version, e.g. champion")
    args = ap.parse_args()

    cost = CostMatrix(fn=args.cost_fn, fp=args.cost_fp)

    setup_mlflow()

    df = load_data()
    X_train, X_test, y_train, y_test = train_test(df, args.split)

    estimator, pipeline = build_estimator(args.model, args.calibration)
    # Threshold selection uses shuffled CV inside the training period for both splits. With --split time
    # the test period is still strictly in the future; only the threshold is tuned on a mix of past rows.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    run_name = args.model if args.calibration == "none" else f"{args.model}+{args.calibration}"
    if args.split != "random":
        run_name += f"@{args.split}"

    with mlflow.start_run(run_name=run_name) as run:
        print(f"[{run_name}] 5-fold CV on train ...")
        oof = cross_val_predict(estimator, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        cv_best_f1, thr_f1 = best_f1_threshold(y_train, oof)
        cv_min_cost, thr_cost = min_cost_threshold(y_train, oof, cost)
        threshold = thr_cost if args.threshold_objective == "cost" else thr_f1
        candidates = {"default 0.5": 0.5, "best F1": thr_f1, "min cost": thr_cost,
                      "Bayes": cost.bayes_threshold()}

        print(f"[{run_name}] fitting on full train, scoring test ...")
        estimator.fit(X_train, y_train)
        proba_test = estimator.predict_proba(X_test)[:, 1]
        pred_test = proba_test >= threshold
        test = scores(y_test, proba_test, threshold, cost)
        cv_scores = scores(y_train, oof, threshold, cost)

        # What the cost-based threshold buys, on test, against simpler policies
        cost_default = expected_cost(y_test, proba_test >= 0.5, cost)
        cost_f1 = expected_cost(y_test, proba_test >= thr_f1, cost)
        cost_no_model = expected_cost(y_test, np.zeros(len(y_test), bool), cost)
        ci = bootstrap_ci(y_test, proba_test, threshold, cost, n_boot=args.n_boot, seed=SEED)

        # Pipelines log their classifier's params; the rule baselines (src/rules.py) are bare estimators
        steps = getattr(pipeline, "named_steps", None)
        clf = steps["classifier"] if steps else pipeline
        clf_params = {f"clf_{k}": v for k, v in clf.get_params(deep=False).items()
                      if isinstance(v, (int, float, str, bool)) or v is None}
        mlflow.log_params({
            "model": args.model, "calibration": args.calibration, "split": args.split,
            "train_failure_rate": round(float(y_train.mean()), 4),
            "test_failure_rate": round(float(y_test.mean()), 4),
            "steps": " > ".join(steps) if steps else type(pipeline).__name__,
            "threshold_objective": args.threshold_objective, "threshold": round(threshold, 4),
            "threshold_f1": round(thr_f1, 4), "threshold_cost": round(thr_cost, 4),
            "threshold_bayes": round(cost.bayes_threshold(), 4),
            "n_train": len(X_train), "n_test": len(X_test), "cv_folds": 5, "n_boot": args.n_boot,
            **cost.as_params(), **clf_params,
        })
        mlflow.log_metrics({
            "cv_pr_auc": cv_scores["pr_auc"], "cv_roc_auc": cv_scores["roc_auc"], "cv_best_f1": cv_best_f1,
            "cv_min_cost": cv_min_cost, "cv_brier": cv_scores["brier"], "cv_ece": cv_scores["ece"],
            **{f"test_{k}": v for k, v in test.items()},
            "test_cost_at_0_5": cost_default, "test_cost_at_f1_threshold": cost_f1,
            "test_cost_no_model": cost_no_model,
            "test_cost_saving_vs_0_5": 1 - test["expected_cost"] / cost_default if cost_default else 0.0,
            "test_cost_saving_vs_no_model": 1 - test["expected_cost"] / cost_no_model,
            **{f"test_{r.metric}_ci_low": r.ci_low for r in ci.itertuples()},
            **{f"test_{r.metric}_ci_high": r.ci_high for r in ci.itertuples()},
        })

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            mlflow.log_artifact(str(plot_test_evaluation(y_test, proba_test, threshold, tmp)), "evaluation")
            mlflow.log_artifact(str(plot_calibration_and_cost(
                y_train, oof, y_test, proba_test, cost, candidates, tmp)), "evaluation")

            by_type = recall_by_subtype(df.loc[X_test.index], pred_test)
            ci.to_csv(tmp / "test_metrics_ci.csv", index=False)
            by_type.to_csv(tmp / "recall_by_failure_type.csv", index=False)
            # Row-level predictions: compare.py and notebook 03 use them for paired tests and error analysis
            pd.DataFrame({"row": X_test.index, "y_true": y_test.to_numpy(), "proba": proba_test,
                          "pred": pred_test.astype(int)}).to_csv(tmp / "test_predictions.csv", index=False)
            pd.DataFrame({"row": X_train.index, "y_true": y_train.to_numpy(), "proba": oof}).to_csv(
                tmp / "oof_predictions.csv", index=False)
            for f in ["test_metrics_ci.csv", "recall_by_failure_type.csv", "test_predictions.csv",
                      "oof_predictions.csv"]:
                mlflow.log_artifact(str(tmp / f), "evaluation")

        info = log_failure_model(FailureModel(estimator, threshold), X_test.head(5), register=not args.no_register)

        print(f"\nRun {run.info.run_id}")
        print(f"Cost matrix: FN={cost.fn:g}, FP/inspection={cost.fp:g}  "
              f"(Bayes threshold if calibrated: {cost.bayes_threshold():.3f})")
        print(f"Thresholds from train OOF: F1 {thr_f1:.3f} | min cost {thr_cost:.3f} "
              f"-> using {args.threshold_objective}: {threshold:.3f}")
        print(f"CV   PR-AUC {cv_scores['pr_auc']:.4f}  best F1 {cv_best_f1:.4f}  min cost {cv_min_cost:.4f}  "
              f"Brier {cv_scores['brier']:.4f}  ECE {cv_scores['ece']:.4f}")
        print(f"Test expected cost per cycle: {test['expected_cost']:.4f}  "
              f"(threshold 0.5: {cost_default:.4f}, F1 threshold: {cost_f1:.4f}, no model: {cost_no_model:.4f})")
        print("\nTest metrics with bootstrap 95% CI:")
        print(ci.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        print("\nRecall by failure type:")
        print(by_type.to_string(index=False))

        if not args.no_register:
            version = info.registered_model_version
            client = MlflowClient()
            client.update_model_version(
                REGISTERED_MODEL, version,
                description=f"{run_name}, threshold {threshold:.3f} ({args.threshold_objective}), "
                            f"cost FN={cost.fn:g}/FP={cost.fp:g}, test cost {test['expected_cost']:.4f}, "
                            f"test F1 {test['f1']:.3f}, test PR-AUC {test['pr_auc']:.3f}")
            print(f"Registered {REGISTERED_MODEL} version {version}")
            if args.alias:
                client.set_registered_model_alias(REGISTERED_MODEL, args.alias, version)
                print(f"Alias '{args.alias}' -> version {version}")


if __name__ == "__main__":
    main()
