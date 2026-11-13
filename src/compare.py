"""Is model B really better than model A, or is it test-set noise?

Loads the row-level test predictions that train.py logs (evaluation/test_predictions.csv) and, for each
run against a reference run, reports a paired bootstrap 95% CI of the metric difference and an exact
McNemar test on the 0/1 decisions. All runs share the same test rows (data.train_test), which is what
makes the comparison paired.

Examples (run from the project root):
    python -m src.compare                              # latest run of each name, reference = lowest test cost
    python -m src.compare --reference rf_eng
    python -m src.compare --split time                 # compare the runs trained with --split time
    python -m src.compare --runs <run_id_a> <run_id_b>

Runs logged before evaluation/test_predictions.csv existed are skipped: re-run train.py for them.
"""
import argparse
import os

import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

from src.data import SPLITS
from src.evaluation import CostMatrix, mcnemar, paired_bootstrap
from src.train import DEFAULT_TRACKING_URI, EXPERIMENT

PRED_PATH = "evaluation/test_predictions.csv"


def load_predictions(run_id: str) -> pd.DataFrame | None:
    try:
        path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path=PRED_PATH)
    except Exception:
        return None
    return pd.read_csv(path).sort_values("row").reset_index(drop=True)


def pick_runs(client: MlflowClient, run_ids, split: str):
    if run_ids:
        return [client.get_run(r) for r in run_ids]
    exp = client.get_experiment_by_name(EXPERIMENT)
    if exp is None:
        raise SystemExit(f"Experiment '{EXPERIMENT}' not found. Run train.py first.")
    latest = {}
    for run in client.search_runs([exp.experiment_id], "attributes.status = 'FINISHED'",
                                  order_by=["attributes.start_time DESC"]):
        if run.data.params.get("split", "random") != split:  # runs before --split existed were random
            continue
        latest.setdefault(run.info.run_name, run)  # newest run per name
    return list(latest.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", help="run ids to compare (default: latest run of each name)")
    ap.add_argument("--reference", help="run name or id used as A (default: lowest test expected cost)")
    ap.add_argument("--split", choices=SPLITS, default="random",
                    help="compare runs trained with this split (ignored with --runs)")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    client = MlflowClient()

    runs = {}
    for run in pick_runs(client, args.runs, args.split):
        preds = load_predictions(run.info.run_id)
        if preds is None:
            print(f"skip {run.info.run_name} ({run.info.run_id[:8]}): no {PRED_PATH}, re-run train.py")
            continue
        runs[run.info.run_name] = (run, preds)
    if len(runs) < 2:
        raise SystemExit("Need at least two runs with test predictions to compare.")

    # Every run must have scored exactly the same rows, otherwise the test is not paired
    rows = {name: tuple(p["row"]) for name, (_, p) in runs.items()}
    if len(set(rows.values())) != 1:
        raise SystemExit("Runs were scored on different test rows; re-run them with the current train.py.")

    # Cost matrices must match too, or expected costs are not comparable
    costs = {(float(r.data.params.get("cost_fn", "nan")), float(r.data.params.get("cost_fp", "nan")))
             for r, _ in runs.values()}
    if len(costs) != 1:
        raise SystemExit(f"Runs use different cost matrices {costs}; compare runs trained with the same costs.")
    cost = CostMatrix(*costs.pop())

    summary = pd.DataFrame([{
        "run": name, "run_id": r.info.run_id[:8], "threshold": float(r.data.params["threshold"]),
        "test_cost": r.data.metrics.get("test_expected_cost", np.nan),
        "test_f1": r.data.metrics.get("test_f1", np.nan), "test_pr_auc": r.data.metrics.get("test_pr_auc", np.nan),
        "test_brier": r.data.metrics.get("test_brier", np.nan),
    } for name, (r, _) in runs.items()]).sort_values("test_cost")
    print(f"Cost matrix: FN={cost.fn:g}, FP={cost.fp:g}\n")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    if args.reference:
        ref = next((n for n, (r, _) in runs.items() if args.reference in (n, r.info.run_id)), None)
        if ref is None:
            raise SystemExit(f"Reference '{args.reference}' is not among {list(runs)}")
    else:
        ref = summary.iloc[0]["run"]

    ref_run, ref_pred = runs[ref]
    thr_a = float(ref_run.data.params["threshold"])
    y = ref_pred["y_true"].to_numpy()
    for name, (run, pred) in runs.items():
        if name == ref:
            continue
        thr_b = float(run.data.params["threshold"])
        print(f"\n===== A = {ref}  vs  B = {name}  (paired bootstrap, {args.n_boot} replicates) =====")
        diff = paired_bootstrap(y, ref_pred["proba"], thr_a, pred["proba"], thr_b, cost, n_boot=args.n_boot)
        diff["significant"] = (diff.ci_low > 0) | (diff.ci_high < 0)
        print(diff.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        m = mcnemar(y, ref_pred["pred"], pred["pred"])
        print(f"McNemar on decisions: only A right {m['only_A_right']}, only B right {m['only_B_right']}, "
              f"p = {m['p_value']:.4f}")
    print("\nReading: expected_cost and brier are lower-is-better, so a negative diff means B is better. "
          "'significant' = 95% CI excludes 0.")


if __name__ == "__main__":
    main()
