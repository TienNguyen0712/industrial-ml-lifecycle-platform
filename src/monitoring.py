"""Drift monitoring: compare a batch of production data (current) with a reference window and decide whether
the model needs attention.

Checks
    Data drift        per input feature: PSI and Kolmogorov-Smirnov (numeric), PSI and chi-square (Type)
    Prediction drift  PSI of the predicted probability, and the alarm rate (share flagged for inspection)
    Performance       only when the current batch has labels (they usually arrive days later): recall,
                      precision and expected cost against the reference window. Cost is compared relative
                      to the "no model" cost, because raw cost rises with the failure rate even when the
                      model is as good as before.

A feature counts as drifted when the shift is both statistically clear and large enough to matter
(PSI > 0.2, or p < 0.01 with a KS statistic / total-variation distance > 0.1). With thousands of rows a p-value
alone flags differences far too small to matter.

Examples (run from the project root):
    python -m src.simulate_drift --scenario cooling_degradation
    python -m src.monitoring --reference monitoring_data/reference.csv \
        --current monitoring_data/current_cooling_degradation.csv --out reports/cooling.json --html
Exit code 0, or 2 with --fail-on-alert when an alert fires (for schedulers / CI).
"""
import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

from src.data import INPUT_COLUMNS, NUMERIC_INPUTS, TARGET
from src.evaluation import CostMatrix, expected_cost

EPS = 1e-4


@dataclass(frozen=True)
class Rules:
    psi: float = 0.2                 # feature or prediction PSI above this = significant shift
    p_value: float = 0.01
    effect: float = 0.1              # KS statistic (numeric) / total variation distance (Type)
    max_drifted_share: float = 0.3   # alert when more than this share of the 6 inputs drift ...
    severe_psi: float = 0.5          # ... or when any single input shifts this much (e.g. product mix change)
    alarm_rate_ratio: tuple = (0.5, 2.0)   # alert when the alarm rate leaves this band around the reference
    min_recall_ratio: float = 0.8    # with labels: alert when recall < 80% of the reference recall
    max_cost_ratio: float = 1.5      # with labels: alert when cost relative to "no model" > 150% of reference


def psi(reference, current, bins: int = 10) -> float:
    """Population Stability Index with quantile bins of the reference. <0.1 stable, 0.1-0.2 moderate, >0.2 large."""
    reference, current = np.asarray(reference, float), np.asarray(current, float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    if len(edges) < 3:  # (almost) constant reference: one bin on each side of its value
        edges = np.array([-np.inf, np.median(reference), np.inf])
    ref = np.histogram(reference, edges)[0] / len(reference)
    cur = np.histogram(current, edges)[0] / len(current)
    ref, cur = np.clip(ref, EPS, None), np.clip(cur, EPS, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def categorical_psi(reference: pd.Series, current: pd.Series) -> tuple[float, float, float]:
    """(PSI, chi-square p-value, total variation distance) between two categorical samples."""
    cats = sorted(set(reference) | set(current))
    ref = reference.value_counts().reindex(cats, fill_value=0)
    cur = current.value_counts().reindex(cats, fill_value=0)
    p_ref, p_cur = np.clip(ref / ref.sum(), EPS, None), np.clip(cur / cur.sum(), EPS, None)
    value = float(np.sum((p_cur - p_ref) * np.log(p_cur / p_ref)))
    p_value = float(chi2_contingency(np.vstack([ref, cur]))[1]) if len(cats) > 1 else 1.0
    tvd = float(0.5 * np.abs(ref / ref.sum() - cur / cur.sum()).sum())
    return value, p_value, tvd


def feature_drift(reference: pd.DataFrame, current: pd.DataFrame, rules: Rules = Rules()) -> pd.DataFrame:
    rows = []
    for f in NUMERIC_INPUTS:
        ks = ks_2samp(reference[f], current[f])
        rows.append({"feature": f, "test": "KS", "psi": psi(reference[f], current[f]),
                     "p_value": float(ks.pvalue), "effect": float(ks.statistic),
                     "reference_mean": float(reference[f].mean()), "current_mean": float(current[f].mean())})
    value, p_value, tvd = categorical_psi(reference["Type"], current["Type"])
    rows.append({"feature": "Type", "test": "chi2", "psi": value, "p_value": p_value, "effect": tvd,
                 "reference_mean": np.nan, "current_mean": np.nan})
    out = pd.DataFrame(rows)
    out["drifted"] = (out.psi > rules.psi) | ((out.p_value < rules.p_value) & (out.effect > rules.effect))
    return out


def performance(y, proba, threshold: float, cost: CostMatrix) -> dict:
    y, pred = np.asarray(y).astype(bool), np.asarray(proba) >= threshold
    return {
        "n": int(len(y)), "failures": int(y.sum()), "failure_rate": float(y.mean()),
        "recall": float(pred[y].mean()) if y.any() else float("nan"),
        "precision": float(y[pred].mean()) if pred.any() else float("nan"),
        "expected_cost": expected_cost(y, pred, cost),
        # 1.0 = no better than never flagging; lower is better. Stable when the failure rate changes.
        "cost_vs_no_model": expected_cost(y, pred, cost) / max(cost.fn * y.mean(), 1e-12),
    }


def check(reference: pd.DataFrame, current: pd.DataFrame, model=None, rules: Rules = Rules(),
          cost: CostMatrix = CostMatrix()) -> dict:
    """Run every check. `model` is a FailureModel (.predict(None, X), .threshold) or None for data drift only.
    Labels are used when both frames have the TARGET column."""
    features = feature_drift(reference, current, rules)
    share = float(features.drifted.mean())
    alerts = []
    severe = features.feature[features.psi > rules.severe_psi].tolist()
    if share > rules.max_drifted_share or severe:
        alerts.append(f"data drift: {int(features.drifted.sum())}/{len(features)} inputs drifted "
                      f"({', '.join(features.feature[features.drifted])})"
                      + (f"; severe shift in {', '.join(severe)}" if severe else ""))

    report = {"rules": asdict(rules), "n_reference": len(reference), "n_current": len(current),
              "drifted_share": share, "features": features.to_dict(orient="records")}

    if model is not None:
        p_ref = model.predict(None, reference[INPUT_COLUMNS])["failure_probability"].to_numpy()
        p_cur = model.predict(None, current[INPUT_COLUMNS])["failure_probability"].to_numpy()
        thr = float(model.threshold)
        alarm_ref, alarm_cur = float(np.mean(p_ref >= thr)), float(np.mean(p_cur >= thr))
        ratio = alarm_cur / alarm_ref if alarm_ref else float("inf")
        report["prediction"] = {"threshold": thr, "psi": psi(p_ref, p_cur), "alarm_rate_reference": alarm_ref,
                                "alarm_rate_current": alarm_cur, "alarm_rate_ratio": ratio,
                                "mean_probability_reference": float(p_ref.mean()),
                                "mean_probability_current": float(p_cur.mean())}
        if report["prediction"]["psi"] > rules.psi:
            alerts.append(f"prediction drift: PSI {report['prediction']['psi']:.3f}")
        low, high = rules.alarm_rate_ratio
        if not low <= ratio <= high:
            alerts.append(f"alarm rate {alarm_ref:.2%} -> {alarm_cur:.2%} (x{ratio:.2f})")

        # Labels arrive late: score performance on the rows that already have one
        cur_labelled = current[TARGET].notna().to_numpy() if TARGET in current else np.zeros(len(current), bool)
        if TARGET in reference and cur_labelled.any():
            perf_ref = performance(reference[TARGET], p_ref, thr, cost)
            perf_cur = performance(current.loc[cur_labelled, TARGET], p_cur[cur_labelled], thr, cost)
            perf_cur["labelled_share"] = float(cur_labelled.mean())
            report["performance"] = {"reference": perf_ref, "current": perf_cur}
            if perf_ref["recall"] and perf_cur["recall"] < rules.min_recall_ratio * perf_ref["recall"]:
                alerts.append(f"recall {perf_ref['recall']:.2f} -> {perf_cur['recall']:.2f}")
            # Raw cost rises whenever more machines really fail, even with a perfect model. Compare the cost
            # relative to "no model" (never flag = FN cost x failure rate), which only rises if the model degrades.
            if perf_cur["cost_vs_no_model"] > rules.max_cost_ratio * perf_ref["cost_vs_no_model"]:
                alerts.append(f"cost relative to no model {perf_ref['cost_vs_no_model']:.3f} -> "
                              f"{perf_cur['cost_vs_no_model']:.3f} (raw cost {perf_ref['expected_cost']:.4f} -> "
                              f"{perf_cur['expected_cost']:.4f})")

    report["alerts"] = alerts
    report["action"] = "investigate / retrain" if alerts else "none"
    return report


def load_current(path: Path, since: str | None = None, labels: Path | None = None) -> pd.DataFrame:
    """A CSV of readings, or the API's prediction logs (optionally with late labels joined on request_id)."""
    from src.prediction_log import attach_labels, load_logs

    current = load_logs(path, since) if Path(path).is_dir() else pd.read_csv(path)
    if labels is not None:
        current = attach_labels(current, pd.read_csv(labels))
    return current


def evidently_html(reference: pd.DataFrame, current: pd.DataFrame, path: Path) -> bool:
    """Optional visual report with Evidently (>= 0.7). Returns False if it is not installed or its API differs."""
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset

        snapshot = Report([DataDriftPreset()]).run(current_data=current[INPUT_COLUMNS],
                                                   reference_data=reference[INPUT_COLUMNS])
        snapshot.save_html(str(path))
        return True
    except Exception as e:  # optional extra: never fail the monitor because of the HTML report
        print(f"Evidently HTML report skipped: {e}")
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", required=True, type=Path)
    ap.add_argument("--current", required=True, type=Path,
                    help="CSV of readings, or the API's prediction log directory (PREDICTION_LOG_DIR)")
    ap.add_argument("--since", help="with a log directory: only predictions from this UTC date/time")
    ap.add_argument("--labels", type=Path, help="CSV request_id,Machine failure joined onto logged predictions")
    ap.add_argument("--model-uri", help="default: $MODEL_URI or models:/machine-failure-classifier@champion")
    ap.add_argument("--no-model", action="store_true", help="data drift only")
    ap.add_argument("--out", type=Path, default=Path("reports/drift_report.json"))
    ap.add_argument("--html", action="store_true", help="also write an Evidently HTML report next to --out")
    ap.add_argument("--fail-on-alert", action="store_true", help="exit with code 2 when an alert fires")
    args = ap.parse_args()

    reference = pd.read_csv(args.reference)
    current = load_current(args.current, args.since, args.labels)
    model = None
    if not args.no_model:
        from src.api import load_model

        loaded = load_model(args.model_uri)
        model = loaded.model
        print(f"Model: {loaded.uri} (version {loaded.version}, threshold {model.threshold:.3f})")

    report = check(reference, current, model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    if args.html:
        evidently_html(reference, current, args.out.with_suffix(".html"))

    table = pd.DataFrame(report["features"])[["feature", "psi", "p_value", "effect", "drifted"]]
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    if "prediction" in report:
        p = report["prediction"]
        print(f"prediction PSI {p['psi']:.4f} | alarm rate {p['alarm_rate_reference']:.2%} -> "
              f"{p['alarm_rate_current']:.2%}")
    if "performance" in report:
        r, c = report["performance"]["reference"], report["performance"]["current"]
        print(f"recall {r['recall']:.3f} -> {c['recall']:.3f} | cost {r['expected_cost']:.4f} -> "
              f"{c['expected_cost']:.4f} | failure rate {r['failure_rate']:.2%} -> {c['failure_rate']:.2%}")
    print("ALERTS:" if report["alerts"] else "No alerts.", *report["alerts"], sep="\n  ")
    print(f"Report -> {args.out}")
    if args.fail_on_alert and report["alerts"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
