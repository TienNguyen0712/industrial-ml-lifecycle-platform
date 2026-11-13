import numpy as np
import pytest

from src.evaluation import (BOOT_METRICS, CostMatrix, best_f1_threshold, bootstrap_ci, cost_curve,
                            expected_calibration_error, expected_cost, mcnemar, min_cost_threshold,
                            paired_bootstrap, scores)

COST = CostMatrix(fn=20, fp=1)


@pytest.fixture
def noisy():
    """Imbalanced labels and an informative score with many ties (rounded to 2 decimals)."""
    rng = np.random.default_rng(0)
    y = (rng.random(3000) < 0.05).astype(int)
    proba = np.clip(np.round(0.3 * y + rng.normal(0.1, 0.12, len(y)), 2), 0, 1)
    return y, proba


def test_bayes_threshold_default_cost():
    assert CostMatrix().bayes_threshold() == pytest.approx(1 / 20)


def test_expected_cost_by_hand():
    # TP, FN, FP, TN -> 1 + 20 + 1 + 0 = 22 over 4 cycles
    assert expected_cost([1, 1, 0, 0], [1, 0, 1, 0], COST) == pytest.approx(5.5)


def test_cost_curve_matches_brute_force(noisy):
    y, proba = noisy
    thresholds, costs = cost_curve(y, proba, COST)
    assert np.all(np.diff(thresholds) < 0)  # strictly descending
    for t, c in zip(thresholds, costs):
        assert c == pytest.approx(expected_cost(y, proba >= t, COST))


def test_cost_curve_starts_with_no_model_policy(noisy):
    y, proba = noisy
    thresholds, costs = cost_curve(y, proba, COST)
    assert thresholds[0] > proba.max()
    assert costs[0] == pytest.approx(COST.fn * y.mean())


def test_min_cost_threshold_beats_every_grid_threshold(noisy):
    y, proba = noisy
    best_cost, best_t = min_cost_threshold(y, proba, COST)
    assert best_cost == pytest.approx(expected_cost(y, proba >= best_t, COST))
    for t in np.linspace(0, 1, 101):
        assert best_cost <= expected_cost(y, proba >= t, COST) + 1e-12


def test_perfect_scores_give_zero_misses():
    y = np.array([0] * 90 + [1] * 10)
    best_cost, t = min_cost_threshold(y, y.astype(float), COST)
    assert best_cost == pytest.approx(COST.tp * 10 / 100)  # only the inspections of real failures
    assert np.array_equal(y.astype(float) >= t, y.astype(bool))


def test_best_f1_threshold_on_separable_data():
    y = np.array([0, 0, 0, 1, 1])
    f1, t = best_f1_threshold(y, np.array([0.1, 0.2, 0.3, 0.8, 0.9]))
    assert f1 == pytest.approx(1.0)
    assert 0.3 < t <= 0.8


def test_ece_small_when_calibrated_large_when_not():
    rng = np.random.default_rng(1)
    p = rng.random(50_000)
    y = (rng.random(len(p)) < p).astype(int)
    assert expected_calibration_error(y, p) < 0.02
    assert expected_calibration_error(y, np.clip(p + 0.3, 0, 1)) > 0.2


def test_ece_constant_prediction():
    y = np.array([0, 0, 0, 1])
    assert expected_calibration_error(y, np.full(4, 0.25)) == pytest.approx(0.0)


def test_scores_keys(noisy):
    y, proba = noisy
    s = scores(y, proba, 0.3, COST)
    assert set(BOOT_METRICS) <= set(s)
    assert 0 <= s["alarm_rate"] <= 1


def test_bootstrap_ci_shape_order_and_reproducibility(noisy):
    y, proba = noisy
    a = bootstrap_ci(y, proba, 0.3, COST, n_boot=50, seed=3)
    b = bootstrap_ci(y, proba, 0.3, COST, n_boot=50, seed=3)
    assert list(a.metric) == BOOT_METRICS
    assert (a.ci_low <= a.ci_high).all()
    assert a.equals(b)


def test_paired_bootstrap_of_a_model_with_itself_is_zero(noisy):
    y, proba = noisy
    d = paired_bootstrap(y, proba, 0.3, proba, 0.3, COST, n_boot=30)
    assert np.allclose(d[["diff_B_minus_A", "ci_low", "ci_high"]].to_numpy(), 0)


def test_mcnemar():
    y = np.zeros(20, int)
    a = np.zeros(20, int)            # always right
    b = a.copy()
    b[:10] = 1                       # wrong on 10 rows where A is right
    r = mcnemar(y, a, b)
    assert (r["only_A_right"], r["only_B_right"]) == (10, 0)
    assert r["p_value"] == pytest.approx(2 * 0.5 ** 10)
    assert mcnemar(y, a, a)["p_value"] == 1.0
