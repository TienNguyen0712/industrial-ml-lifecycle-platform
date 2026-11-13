import numpy as np
import pytest

from src.data import INPUT_COLUMNS, split_xy
from src.model import MODELS, FailureModel


@pytest.mark.parametrize("name", sorted(MODELS))
def test_each_pipeline_fits_on_raw_sensor_columns(name, small_sample):
    X, y = split_xy(small_sample)
    pipe = MODELS[name]().fit(X, y)
    proba = pipe.predict_proba(X)[:, 1]
    assert proba.shape == (len(X),)
    assert np.all((proba >= 0) & (proba <= 1))
    assert proba[y.to_numpy() == 1].mean() > proba[y.to_numpy() == 0].mean()  # learned something


def test_failure_model_output_contract(small_sample):
    X, y = split_xy(small_sample)
    wrapped = FailureModel(MODELS["xgb_eng"]().fit(X, y), threshold=0.3)

    raw = small_sample[INPUT_COLUMNS].head(20).copy()
    raw["Tool wear"] = raw["Tool wear"].astype(int)  # serving may send ints; the wrapper casts them
    out = wrapped.predict(None, raw)

    assert list(out.columns) == ["failure_probability", "failure_prediction"]
    assert out["failure_prediction"].dtype == np.int64
    expected = (out["failure_probability"] >= 0.3).astype(np.int64)
    assert (out["failure_prediction"] == expected).all()


def test_failure_model_ignores_extra_columns(small_sample):
    X, y = split_xy(small_sample)
    wrapped = FailureModel(MODELS["xgb_eng"]().fit(X, y), threshold=0.5)
    with_extra = small_sample.head(5)  # still has target and subtype columns
    assert len(wrapped.predict(None, with_extra)) == 5
