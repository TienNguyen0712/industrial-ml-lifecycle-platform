"""Evaluation helpers: business cost, threshold choice, calibration, bootstrap CIs and paired tests.

All functions take plain arrays: y (0/1), proba (failure probability) and, where needed, a threshold.
A sample is flagged as a failure when proba >= threshold.
"""
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.calibration import calibration_curve
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)


@dataclass(frozen=True)
class CostMatrix:
    """Relative cost of each outcome, in units of "one inspection".

    Assumptions (stated, not measured; change them with --cost-fn / --cost-fp in train.py):
    - fp: a false alarm sends a technician to inspect a healthy machine -> 1 unit.
    - tp: a caught failure also costs one inspection; the repair itself is paid either way,
      so it cancels out when comparing decisions -> same as fp.
    - fn: a missed failure means an unplanned breakdown (line stop, scrap, emergency repair)
      -> fn units on top of the repair. Default 20.
    - tn: nothing happens -> 0.
    """
    fn: float = 20.0
    fp: float = 1.0

    @property
    def tp(self) -> float:
        return self.fp

    @property
    def tn(self) -> float:
        return 0.0

    def bayes_threshold(self) -> float:
        """Optimal threshold if probabilities were perfectly calibrated:
        flag when p*tp + (1-p)*fp < p*fn + (1-p)*tn  <=>  p > (fp - tn) / ((fp - tn) + (fn - tp))."""
        return (self.fp - self.tn) / ((self.fp - self.tn) + (self.fn - self.tp))

    def as_params(self) -> dict:
        return {f"cost_{k}": v for k, v in asdict(self).items()}


def expected_cost(y, pred, cost: CostMatrix) -> float:
    """Average cost per sample (per machine cycle) of the 0/1 decisions `pred`."""
    y, pred = np.asarray(y).astype(bool), np.asarray(pred).astype(bool)
    total = (cost.tp * np.sum(y & pred) + cost.fp * np.sum(~y & pred)
             + cost.fn * np.sum(y & ~pred) + cost.tn * np.sum(~y & ~pred))
    return float(total / len(y))


def cost_curve(y, proba, cost: CostMatrix):
    """Expected cost for every distinct threshold, computed in one pass over the sorted scores.

    Returns (thresholds, costs) with thresholds descending. The first entry is a threshold above the
    max score (flag nothing), so the "no model" policy is always a candidate.
    """
    y, proba = np.asarray(y).astype(int), np.asarray(proba, dtype=float)
    order = np.argsort(-proba, kind="mergesort")
    p_sorted, y_sorted = proba[order], y[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    last_of_value = np.r_[np.diff(p_sorted) != 0, True]  # with ties, flag all samples sharing a score
    thresholds, tp, fp = p_sorted[last_of_value], tp[last_of_value], fp[last_of_value]
    n_pos, n = y.sum(), len(y)
    fn, tn = n_pos - tp, (n - n_pos) - fp
    costs = (cost.tp * tp + cost.fp * fp + cost.fn * fn + cost.tn * tn) / n

    no_model = cost.fn * n_pos / n + cost.tn * (n - n_pos) / n
    return np.r_[np.nextafter(p_sorted[0], np.inf), thresholds], np.r_[no_model, costs]


def min_cost_threshold(y, proba, cost: CostMatrix):
    """(min expected cost, threshold) over all thresholds."""
    thresholds, costs = cost_curve(y, proba, cost)
    i = int(np.argmin(costs))
    return float(costs[i]), float(thresholds[i])


def best_f1_threshold(y, proba):
    """(best F1, threshold) over all thresholds."""
    precision, recall, thresholds = precision_recall_curve(y, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    i = int(np.nanargmax(f1[:-1]))
    return float(f1[i]), float(thresholds[i])


def expected_calibration_error(y, proba, n_bins: int = 10) -> float:
    """ECE with equal-count (quantile) bins, which suits a 3% positive rate better than equal-width bins."""
    y, proba = np.asarray(y), np.asarray(proba, dtype=float)
    edges = np.unique(np.quantile(proba, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 2:  # every prediction identical -> a single bin
        return float(abs(proba.mean() - y.mean()))
    bins = np.clip(np.searchsorted(edges, proba, side="right") - 1, 0, len(edges) - 2)
    ece = 0.0
    for b in np.unique(bins):
        m = bins == b
        ece += m.mean() * abs(proba[m].mean() - y[m].mean())
    return float(ece)


def scores(y, proba, threshold: float, cost: CostMatrix) -> dict:
    """All metrics for one set of predictions. expected_cost: lower is better; everything else higher is better
    except brier and ece (lower is better)."""
    y, proba = np.asarray(y), np.asarray(proba, dtype=float)
    pred = proba >= threshold
    return {
        "pr_auc": average_precision_score(y, proba),
        "roc_auc": roc_auc_score(y, proba),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "expected_cost": expected_cost(y, pred, cost),
        "brier": brier_score_loss(y, proba),
        "ece": expected_calibration_error(y, proba),
        "alarm_rate": float(pred.mean()),
    }


BOOT_METRICS = ["pr_auc", "roc_auc", "precision", "recall", "f1", "expected_cost", "brier"]


def _stratified_indices(y, n_boot: int, seed: int):
    """Resample positives and negatives separately so every replicate keeps the original class counts
    (with ~68 failures in the test set a plain bootstrap can drift a lot in prevalence)."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    for _ in range(n_boot):
        yield np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]


def _boot_scores(y, proba, threshold, cost, idx):
    s = scores(y[idx], proba[idx], threshold, cost)
    return [s[m] for m in BOOT_METRICS]


def bootstrap_ci(y, proba, threshold: float, cost: CostMatrix, n_boot: int = 1000,
                 alpha: float = 0.05, seed: int = 42) -> pd.DataFrame:
    """Percentile CI of each test metric. The threshold stays fixed (it was chosen on train),
    so the interval reflects test-set sampling noise only."""
    y, proba = np.asarray(y).astype(int), np.asarray(proba, dtype=float)
    point = scores(y, proba, threshold, cost)
    boot = np.array([_boot_scores(y, proba, threshold, cost, idx)
                     for idx in _stratified_indices(y, n_boot, seed)])
    low, high = np.quantile(boot, [alpha / 2, 1 - alpha / 2], axis=0)
    return pd.DataFrame({"metric": BOOT_METRICS, "value": [point[m] for m in BOOT_METRICS],
                         "ci_low": low, "ci_high": high})


def paired_bootstrap(y, proba_a, threshold_a, proba_b, threshold_b, cost: CostMatrix,
                     n_boot: int = 1000, alpha: float = 0.05, seed: int = 42) -> pd.DataFrame:
    """CI of (B - A) for each metric, resampling the SAME test rows for both models.

    If the interval excludes 0 the difference is unlikely to be test-set noise. For expected_cost and
    brier a negative difference means B is better.
    """
    y = np.asarray(y).astype(int)
    proba_a, proba_b = np.asarray(proba_a, dtype=float), np.asarray(proba_b, dtype=float)
    a = scores(y, proba_a, threshold_a, cost)
    b = scores(y, proba_b, threshold_b, cost)
    diffs = []
    for idx in _stratified_indices(y, n_boot, seed):
        sa = _boot_scores(y, proba_a, threshold_a, cost, idx)
        sb = _boot_scores(y, proba_b, threshold_b, cost, idx)
        diffs.append(np.subtract(sb, sa))
    diffs = np.array(diffs)
    low, high = np.quantile(diffs, [alpha / 2, 1 - alpha / 2], axis=0)
    lower_is_better = {"expected_cost", "brier"}
    return pd.DataFrame({
        "metric": BOOT_METRICS,
        "A": [a[m] for m in BOOT_METRICS],
        "B": [b[m] for m in BOOT_METRICS],
        "diff_B_minus_A": [b[m] - a[m] for m in BOOT_METRICS],
        "ci_low": low,
        "ci_high": high,
        # share of replicates where B beats A (direction-aware)
        "p_B_better": [float(np.mean(diffs[:, j] < 0 if m in lower_is_better else diffs[:, j] > 0))
                       for j, m in enumerate(BOOT_METRICS)],
    })


def mcnemar(y, pred_a, pred_b) -> dict:
    """Exact McNemar test on the 0/1 decisions of two models over the same rows.

    Only rows where exactly one model is right matter: b = A right & B wrong, c = A wrong & B right.
    Under H0 (same error rate) b ~ Binomial(b + c, 0.5).
    """
    y = np.asarray(y).astype(bool)
    ok_a = np.asarray(pred_a).astype(bool) == y
    ok_b = np.asarray(pred_b).astype(bool) == y
    b, c = int(np.sum(ok_a & ~ok_b)), int(np.sum(~ok_a & ok_b))
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return {"only_A_right": b, "only_B_right": c, "p_value": float(p)}


# ---------------------------------------------------------------- plots

def plot_reliability(y, proba, ax, label: str, n_bins: int = 10):
    """Reliability diagram with quantile bins (most rows sit near 0, equal-width bins would be empty)."""
    frac_pos, mean_pred = calibration_curve(y, proba, n_bins=n_bins, strategy="quantile")
    ax.plot(mean_pred, frac_pos, "o-", label=f"{label} (Brier {brier_score_loss(y, proba):.4f}, "
                                            f"ECE {expected_calibration_error(y, proba, n_bins):.4f})")
    ax.plot([0, 1], [0, 1], ":", color="gray")
    ax.set(xlabel="Mean predicted probability", ylabel="Observed failure rate", title="Reliability diagram")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)


def plot_cost_curve(y, proba, cost: CostMatrix, ax, label: str, marks: dict | None = None):
    """Expected cost vs threshold, with vertical lines for the thresholds in `marks` ({name: threshold})."""
    thresholds, costs = cost_curve(y, proba, cost)
    keep = thresholds[1:] > 0  # log axis: drop threshold 0 (flag everything)
    ax.plot(thresholds[1:][keep], costs[1:][keep], label=label)
    ax.axhline(costs[0], color="gray", ls=":", label=f"No model ({costs[0]:.3f})")
    for name, t in (marks or {}).items():
        c = expected_cost(y, np.asarray(proba) >= t, cost)
        ax.axvline(t, ls="--", lw=1, color=None)
        ax.annotate(f"{name}\n t={t:.3f}\n cost={c:.3f}", (t, c), fontsize=7,
                    xytext=(4, 10), textcoords="offset points")
    ax.set(xscale="log", xlabel="Threshold (log scale)", ylabel="Expected cost per cycle",
           title=f"Cost curve (FN={cost.fn:g}, FP={cost.fp:g})")
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="upper right", fontsize=8)
