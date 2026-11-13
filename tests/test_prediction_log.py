import numpy as np
import pandas as pd
import pytest

from src.data import INPUT_COLUMNS, TARGET
from src.monitoring import check
from src.prediction_log import LOG_COLUMNS, PredictionLogger, attach_labels, load_logs


def fake_out(n, p=0.2):
    return pd.DataFrame({"failure_probability": np.full(n, p), "failure_prediction": np.full(n, int(p >= 0.5))})


def test_log_load_and_attach_labels(tmp_path, df):
    logger = PredictionLogger(tmp_path)
    X = df[INPUT_COLUMNS].head(5)
    ids = logger.log(X, fake_out(5), "7", 0.065) + logger.log(X.head(2), fake_out(2, 0.9), "7", 0.065)
    assert len(set(ids)) == 7

    logs = load_logs(tmp_path)
    assert list(logs.columns) == LOG_COLUMNS
    assert list(logs.request_id) == ids
    assert logs.failure_prediction.tolist() == [0] * 5 + [1] * 2

    labels = pd.DataFrame({"request_id": ids[:3], TARGET: [0, 1, 0]})  # only some outcomes known yet
    labelled = attach_labels(logs, labels)
    assert len(labelled) == 7
    assert labelled[TARGET].notna().sum() == 3


def test_disabled_logger_writes_nothing(tmp_path, df):
    ids = PredictionLogger(None).log(df[INPUT_COLUMNS].head(3), fake_out(3), None, 0.5)
    assert len(ids) == 3 and not any(tmp_path.iterdir())


def test_load_logs_since_filters_by_time(tmp_path, df):
    PredictionLogger(tmp_path).log(df[INPUT_COLUMNS].head(3), fake_out(3), "1", 0.5)
    assert len(load_logs(tmp_path, since="2000-01-01")) == 3
    assert len(load_logs(tmp_path, since="2999-01-01")) == 0


def test_load_logs_missing_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_logs(tmp_path / "nothing")


def test_attach_labels_requires_columns(tmp_path, df):
    PredictionLogger(tmp_path).log(df[INPUT_COLUMNS].head(2), fake_out(2), "1", 0.5)
    with pytest.raises(ValueError):
        attach_labels(load_logs(tmp_path), pd.DataFrame({"id": [1]}))


def test_monitor_scores_only_labelled_rows(df):
    from src.data import split_xy
    from src.model import MODELS, FailureModel

    ref, cur = df.iloc[:1000], df.iloc[1000:2000].copy()
    model = FailureModel(MODELS["rules"]().fit(*split_xy(ref)), threshold=0.5)
    cur.loc[cur.index[500:], TARGET] = np.nan  # second half not confirmed yet
    perf = check(ref, cur, model)["performance"]["current"]
    assert perf["n"] == 500 and perf["labelled_share"] == pytest.approx(0.5)
