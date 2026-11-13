import numpy as np
import pandas as pd
import pytest

from src.features import ENGINEERED, add_features


@pytest.fixture
def rows():
    return pd.DataFrame({
        "Type": ["L", "M", "H"],
        "Air temperature": [300.0, 298.0, 299.0],
        "Process temperature": [310.0, 308.6, 309.0],
        "Rotational speed": [1500.0, 1380.0, 2800.0],
        "Torque": [40.0, 50.0, 8.0],
        "Tool wear": [100.0, 220.0, 0.0],
    })


def test_adds_all_engineered_columns_without_touching_input(rows):
    before = rows.copy()
    out = add_features(rows)
    assert set(ENGINEERED) <= set(out.columns)
    pd.testing.assert_frame_equal(rows, before)


def test_physics_formulas(rows):
    out = add_features(rows)
    np.testing.assert_allclose(out["Temp diff"], [10.0, 10.6, 10.0])
    # power [W] = torque [Nm] * angular speed [rad/s]
    np.testing.assert_allclose(out.loc[0, "Power"], 40 * 1500 * 2 * np.pi / 60)
    np.testing.assert_allclose(out["Strain"], [4000.0, 11000.0, 0.0])


def test_strain_ratio_uses_type_specific_overstrain_limit(rows):
    out = add_features(rows)
    np.testing.assert_allclose(out["Strain ratio"], [4000 / 11000, 11000 / 12000, 0.0])
