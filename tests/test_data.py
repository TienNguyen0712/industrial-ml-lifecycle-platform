import numpy as np
import pytest

from src.data import INPUT_COLUMNS, NUMERIC_INPUTS, SUBTYPES, TARGET, split_xy, train_test


def test_dataset_shape_and_columns(df):
    assert df.shape == (10000, 12)
    assert set(INPUT_COLUMNS + [TARGET] + SUBTYPES) <= set(df.columns)
    assert df[INPUT_COLUMNS].notna().all().all()
    assert set(df["Type"].unique()) == {"L", "M", "H"}


def test_split_xy_casts_numeric_inputs_to_float(df):
    X, y = split_xy(df)
    assert list(X.columns) == INPUT_COLUMNS
    assert all(X[c].dtype == np.float64 for c in NUMERIC_INPUTS)
    assert set(y.unique()) == {0, 1}


def test_random_split_is_stratified_and_deterministic(df):
    X_train, X_test, y_train, y_test = train_test(df, "random")
    assert (len(X_train), len(X_test)) == (8000, 2000)
    assert not set(X_train.index) & set(X_test.index)
    assert abs(y_train.mean() - y_test.mean()) < 0.002
    assert list(train_test(df, "random")[1].index) == list(X_test.index)  # same rows every call


def test_time_split_puts_test_strictly_after_train(df):
    X_train, X_test, y_train, y_test = train_test(df, "time")
    assert (len(X_train), len(X_test)) == (8000, 2000)
    assert X_train.index.max() < X_test.index.min()
    assert list(X_train.index) == list(range(8000))


def test_unknown_split_raises(df):
    with pytest.raises(ValueError):
        train_test(df, "kfold")
