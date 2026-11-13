import numpy as np
import pandas as pd
import pytest

from src.data import TARGET, split_xy
from src.model import MODELS, FailureModel
from src.monitoring import categorical_psi, check, feature_drift, psi
from src.simulate_drift import SCENARIOS, apply_failure_rules, apply_scenario, reference_and_current


@pytest.fixture(scope="module")
def halves(df):
    return reference_and_current(df)


def drifted(report_or_table):
    table = report_or_table if isinstance(report_or_table, pd.DataFrame) else pd.DataFrame(report_or_table)
    return set(table.feature[table.drifted])


# ---------------------------------------------------------------- statistics

def test_psi_zero_for_identical_and_large_for_shifted():
    rng = np.random.default_rng(0)
    x = rng.normal(size=5000)
    assert psi(x, x) == pytest.approx(0.0, abs=1e-9)
    assert psi(x, rng.normal(size=5000)) < 0.05
    assert psi(x, rng.normal(1.0, 1, size=5000)) > 0.2


def test_psi_handles_constant_reference():
    assert np.isfinite(psi(np.zeros(100), np.ones(100)))


def test_categorical_psi():
    a = pd.Series(["L"] * 60 + ["M"] * 30 + ["H"] * 10)
    value, p_value, tvd = categorical_psi(a, a)
    assert value == pytest.approx(0.0, abs=1e-9) and tvd == 0 and p_value == pytest.approx(1.0)
    value, p_value, tvd = categorical_psi(a, pd.Series(["H"] * 100))
    assert value > 0.2 and p_value < 0.01 and tvd == pytest.approx(0.9)


# ---------------------------------------------------------------- simulation

def test_failure_rules_reproduce_dataset_labels(df):
    relabelled = apply_failure_rules(df, df)
    for col in ["HDF", "PWF", "OSF", TARGET]:
        assert (relabelled[col] == df[col]).all(), col


def test_reference_and_current_are_disjoint_held_out_halves(df, halves):
    ref, cur = halves
    assert not set(ref.index) & set(cur.index)
    assert len(ref) + len(cur) == 2000
    assert abs(ref[TARGET].mean() - cur[TARGET].mean()) < 0.003


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_scenarios_keep_shape_and_valid_labels(halves, scenario):
    _, cur = halves
    out = apply_scenario(cur, scenario)
    assert out.shape == cur.shape and out.index.equals(cur.index)
    assert set(out[TARGET].unique()) <= {0, 1}


def test_cooling_degradation_causes_more_heat_failures(halves):
    _, cur = halves
    out = apply_scenario(cur, "cooling_degradation")
    assert out["HDF"].sum() > cur["HDF"].sum()
    assert out[TARGET].mean() > cur[TARGET].mean()


def test_sensor_fault_does_not_change_labels(halves):
    _, cur = halves
    out = apply_scenario(cur, "sensor_fault")
    assert (out[TARGET] == cur[TARGET]).all()
    assert not np.allclose(out["Torque"], cur["Torque"])


# ---------------------------------------------------------------- drift detection

def test_no_false_alarm_without_drift(halves):
    ref, cur = halves
    table = feature_drift(ref, apply_scenario(cur, "none"))
    assert drifted(table) == set()
    assert check(ref, cur)["alerts"] == []


@pytest.mark.parametrize("scenario, expected", [
    ("cooling_degradation", {"Air temperature"}),
    ("spindle_wear", {"Torque"}),
    ("maintenance_lapse", {"Tool wear"}),
    ("product_mix", {"Type"}),
])
def test_shifted_feature_is_flagged(halves, scenario, expected):
    ref, cur = halves
    assert expected <= drifted(feature_drift(ref, apply_scenario(cur, scenario)))


@pytest.fixture(scope="module")
def model(small_sample):
    X, y = split_xy(small_sample)
    return FailureModel(MODELS["rf_eng"]().fit(X, y), threshold=0.5)


def test_cooling_degradation_raises_alarm_rate_and_reports_performance(halves, model):
    ref, cur = halves
    report = check(ref, apply_scenario(cur, "cooling_degradation"), model)
    p = report["prediction"]
    assert p["alarm_rate_current"] > p["alarm_rate_reference"]
    assert report["performance"]["current"]["failure_rate"] > report["performance"]["reference"]["failure_rate"]
    assert report["alerts"] and report["action"] != "none"


def test_single_severe_shift_alerts_without_model(halves):
    ref, cur = halves
    alerts = check(ref, apply_scenario(cur, "product_mix"))["alerts"]  # only Type moves, but a lot
    assert len(alerts) == 1 and "severe shift in Type" in alerts[0]


def test_report_without_labels_skips_performance(halves, model):
    ref, cur = halves
    report = check(ref.drop(columns=[TARGET]), cur.drop(columns=[TARGET]), model)
    assert "prediction" in report and "performance" not in report
