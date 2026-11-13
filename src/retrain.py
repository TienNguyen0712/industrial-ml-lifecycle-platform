"""Champion / challenger retraining with a statistical promotion gate.

1. Monitor   run the drift checks (src/monitoring.py) on labelled production data against the reference.
             No alert -> stop (unless --force): retraining without a reason only adds risk.
2. Split     production rows in time order: the older part joins the training data, the newer part is the
             evaluation set. Neither model has seen the evaluation rows, and they are the closest thing to
             "the data the model will face next".
3. Train     challenger = same model type as the champion, trained on the original training rows + the older
             production rows, threshold re-chosen by cost on 5-fold out-of-fold predictions.
4. Gate      paired bootstrap of expected cost on the evaluation rows (same rows for both models).
             Promote only if the challenger is significantly cheaper (95% CI of the difference below 0).
             "Lower but within noise" keeps the champion: swapping models has a cost of its own.
5. Record    the challenger is registered with alias `challenger` (always, for audit); on promotion the
             `champion` alias moves to it. The decision is logged as an MLflow run and a JSON report.

Examples (run from the project root):
    python -m src.simulate_drift --scenario cooling_degradation
    python -m src.retrain --labelled monitoring_data/current_cooling_degradation.csv
    python -m src.retrain --labelled prediction_logs --labels labels.csv --since 2026-11-01
    python -m src.retrain --labelled monitoring_data/current_none.csv --force --dry-run
After a promotion, restart the API (or rebuild the image with src.export_model) to serve the new champion.
"""
import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.data import INPUT_COLUMNS, NUMERIC_INPUTS, TARGET, load_data, train_test
from src.evaluation import CostMatrix, mcnemar, min_cost_threshold, paired_bootstrap
from src.model import MODELS, SEED, FailureModel
from src.monitoring import check, load_current
from src.train import REGISTERED_MODEL, log_failure_model, setup_mlflow


@dataclass
class GateResult:
    promote: bool
    reason: str
    table: pd.DataFrame      # paired bootstrap, B = challenger minus A = champion
    mcnemar: dict


def promotion_gate(y, p_champion, thr_champion, p_challenger, thr_challenger, cost: CostMatrix,
                   n_boot: int = 2000, seed: int = SEED) -> GateResult:
    """Promote only when the challenger's expected cost is significantly lower on the same rows."""
    table = paired_bootstrap(y, p_champion, thr_champion, p_challenger, thr_challenger, cost,
                             n_boot=n_boot, seed=seed)
    c = table.set_index("metric").loc["expected_cost"]
    test = mcnemar(y, np.asarray(p_champion) >= thr_champion, np.asarray(p_challenger) >= thr_challenger)
    span = f"{c.diff_B_minus_A:+.4f} per cycle, 95% CI [{c.ci_low:+.4f}, {c.ci_high:+.4f}]"
    if c.ci_high < 0:
        return GateResult(True, f"challenger significantly cheaper: {span}", table, test)
    if c.ci_low > 0:
        return GateResult(False, f"challenger significantly MORE expensive: {span}", table, test)
    return GateResult(False, f"no significant difference: {span}", table, test)


def split_by_time(labelled: pd.DataFrame, eval_share: float = 0.5):
    """(older rows for training, newer rows for evaluation); keeps file order when there is no timestamp."""
    rows = labelled.sort_values("timestamp", kind="mergesort") if "timestamp" in labelled else labelled
    cut = int(len(rows) * (1 - eval_share))
    return rows.iloc[:cut], rows.iloc[cut:]


def as_xy(frame: pd.DataFrame):
    X = frame[INPUT_COLUMNS].copy()
    X[NUMERIC_INPUTS] = X[NUMERIC_INPUTS].astype("float64")
    return X.reset_index(drop=True), frame[TARGET].astype(int).reset_index(drop=True)


def train_challenger(model_name: str, production: pd.DataFrame, cost: CostMatrix):
    """Original training rows + labelled production rows -> (FailureModel, info)."""
    X_base, _, y_base, _ = train_test(load_data(), "random")
    X_new, y_new = as_xy(production)
    X = pd.concat([X_base.reset_index(drop=True), X_new], ignore_index=True)
    y = pd.concat([y_base.reset_index(drop=True), y_new], ignore_index=True)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(MODELS[model_name](), X, y, cv=cv, method="predict_proba")[:, 1]
    threshold = min_cost_threshold(y.to_numpy(), oof, cost)[1]
    model = FailureModel(MODELS[model_name]().fit(X, y), threshold)
    return model, {"n_train": len(X), "n_production_rows": len(X_new), "threshold": threshold}


def champion_info(client: MlflowClient):
    mv = client.get_model_version_by_alias(REGISTERED_MODEL, "champion")
    params = client.get_run(mv.run_id).data.params
    return mv, params


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labelled", required=True, type=Path,
                    help="CSV with the six inputs + 'Machine failure', or the API's prediction log directory")
    ap.add_argument("--labels", type=Path, help="with a log directory: CSV request_id,Machine failure")
    ap.add_argument("--since", help="with a log directory: only predictions from this UTC date/time")
    ap.add_argument("--reference", type=Path, default=Path("monitoring_data/reference.csv"),
                    help="reference window for drift checks (default from src.simulate_drift)")
    ap.add_argument("--model", choices=sorted(MODELS), help="challenger type (default: same as the champion)")
    ap.add_argument("--eval-share", type=float, default=0.5, help="newest share of production rows held out")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--force", action="store_true", help="retrain even when monitoring raises no alert")
    ap.add_argument("--dry-run", action="store_true", help="evaluate and report, change nothing in the registry")
    ap.add_argument("--out", type=Path, default=Path("reports/retrain_decision.json"))
    args = ap.parse_args()

    from src.api import load_model  # imported late: pulls in FastAPI

    setup_mlflow()
    client = MlflowClient()
    mv, champ_params = champion_info(client)
    champion = load_model(f"models:/{REGISTERED_MODEL}@champion").model
    cost = CostMatrix(fn=float(champ_params.get("cost_fn", CostMatrix.fn)),
                      fp=float(champ_params.get("cost_fp", CostMatrix.fp)))
    model_name = args.model or champ_params.get("model", "tree_eng")
    print(f"Champion: version {mv.version} ({champ_params.get('model')}, threshold {champion.threshold:.3f})")

    labelled = load_current(args.labelled, args.since, args.labels)
    labelled = labelled[labelled[TARGET].notna()] if TARGET in labelled else labelled.iloc[0:0]
    if len(labelled) < 200 or labelled[TARGET].sum() < 10:
        raise SystemExit(f"Only {len(labelled)} labelled rows ({int(labelled[TARGET].sum()) if len(labelled) else 0}"
                         " failures): too few to train and evaluate a challenger. Wait for more labels.")
    if not args.reference.exists():
        raise SystemExit(f"Reference {args.reference} not found: run `python -m src.simulate_drift` "
                         "or pass --reference")

    # 1. monitor
    report = check(pd.read_csv(args.reference), labelled, champion, cost=cost)
    print("Monitoring alerts:", *(report["alerts"] or ["none"]), sep="\n  ")
    decision = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "champion_version": mv.version,
                "challenger_model": model_name, "alerts": report["alerts"], "dry_run": args.dry_run}
    if not report["alerts"] and not args.force:
        decision.update(action="none", reason="no monitoring alert; nothing to fix")
        _write(args.out, decision)
        print("No retraining: no alert (use --force to retrain anyway).")
        return

    # 2-4. split, train, gate
    older, newer = split_by_time(labelled, args.eval_share)
    print(f"Training challenger ({model_name}) on original train + {len(older)} production rows; "
          f"evaluating on the newest {len(newer)} rows ({int(newer[TARGET].sum())} failures) ...")
    challenger, info = train_challenger(model_name, older, cost)
    X_eval, y_eval = as_xy(newer)
    p_champ = champion.predict(None, X_eval)["failure_probability"].to_numpy()
    p_chal = challenger.predict(None, X_eval)["failure_probability"].to_numpy()
    gate = promotion_gate(y_eval.to_numpy(), p_champ, champion.threshold, p_chal, challenger.threshold, cost,
                          n_boot=args.n_boot)
    print(gate.table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"McNemar: only champion right {gate.mcnemar['only_A_right']}, only challenger right "
          f"{gate.mcnemar['only_B_right']}, p = {gate.mcnemar['p_value']:.4f}")
    print(("PROMOTE: " if gate.promote else "KEEP CHAMPION: ") + gate.reason)

    cost_row = gate.table.set_index("metric").loc["expected_cost"]
    decision.update(action="promote" if gate.promote else "keep", reason=gate.reason,
                    n_eval=len(newer), eval_failures=int(newer[TARGET].sum()), **info,
                    eval_cost_champion=float(cost_row.A), eval_cost_challenger=float(cost_row.B),
                    cost_diff_ci=[float(cost_row.ci_low), float(cost_row.ci_high)], mcnemar=gate.mcnemar)

    # 5. record
    with mlflow.start_run(run_name=f"retrain:{model_name}"):
        mlflow.log_params({"model": model_name, "kind": "retrain", "champion_version": mv.version,
                           "threshold": round(challenger.threshold, 4), "cost_fn": cost.fn, "cost_fp": cost.fp,
                           "n_train": info["n_train"], "n_production_rows": info["n_production_rows"],
                           "n_eval": len(newer), "decision": decision["action"], "dry_run": args.dry_run})
        mlflow.log_metrics({"eval_cost_champion": float(cost_row.A), "eval_cost_challenger": float(cost_row.B),
                            "eval_cost_diff": float(cost_row.diff_B_minus_A),
                            "eval_cost_diff_ci_low": float(cost_row.ci_low),
                            "eval_cost_diff_ci_high": float(cost_row.ci_high)})
        mlflow.log_dict(decision, "retrain/decision.json")
        mlflow.log_text(gate.table.to_csv(index=False), "retrain/paired_bootstrap.csv")
        if not args.dry_run:
            version = log_failure_model(challenger, X_eval.head(5), register=True).registered_model_version
            client.set_registered_model_alias(REGISTERED_MODEL, "challenger", version)
            client.update_model_version(REGISTERED_MODEL, version, description=f"retrain challenger: {gate.reason}")
            decision["challenger_version"] = version
            print(f"Registered challenger as version {version} (alias 'challenger')")
            if gate.promote:
                client.set_registered_model_alias(REGISTERED_MODEL, "champion", version)
                print(f"Alias 'champion' -> version {version}. Restart the API to serve it.")
    _write(args.out, decision)


def _write(path: Path, decision: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(decision, indent=2, default=str), encoding="utf-8")
    print(f"Decision -> {path}")


if __name__ == "__main__":
    main()
