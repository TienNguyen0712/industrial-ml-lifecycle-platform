"""API contract tests with an in-memory model (no MLflow store needed)."""
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api import LoadedModel, create_app
from src.batch_predict import score_csv, score_frame
from src.data import INPUT_COLUMNS, split_xy
from src.explain import Explainer
from src.model import MODELS, FailureModel
from src.prediction_log import PredictionLogger, load_logs

THRESHOLD = 0.3
READING = {"type": "L", "air_temperature": 302.5, "process_temperature": 310.8,
           "rotational_speed": 1320, "torque": 55.0, "tool_wear": 90}


@pytest.fixture(scope="module")
def failure_model(small_sample):
    X, y = split_xy(small_sample)
    return FailureModel(MODELS["rf_eng"]().fit(X, y), threshold=THRESHOLD)


@pytest.fixture(scope="module")
def log_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("prediction_logs")


@pytest.fixture(scope="module")
def client(failure_model, log_dir):
    loaded = LoadedModel(model=failure_model, uri="memory://test", version="7",
                         explainer=Explainer.maybe(failure_model.pipeline))
    app = create_app(loader=lambda: loaded, logger=PredictionLogger(log_dir))
    with TestClient(app) as c:  # `with` runs the lifespan (model load)
        yield c


def test_predictions_are_logged_with_their_request_id(client, log_dir):
    one = client.post("/predict", json=READING, params={"explain": False}).json()
    batch = client.post("/predict/batch", json={"readings": [READING, READING]}).json()
    ids = [one["request_id"]] + [p["request_id"] for p in batch["predictions"]]
    logs = load_logs(log_dir).set_index("request_id")
    assert set(ids) <= set(logs.index)
    assert logs.loc[one["request_id"], "failure_probability"] == pytest.approx(one["failure_probability"])
    assert str(logs.loc[one["request_id"], "model_version"]) == "7"


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_version"] == "7"
    assert body["threshold"] == THRESHOLD


def test_predict_one(client):
    r = client.post("/predict", json=READING, params={"explain": False})
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["failure_probability"] <= 1
    assert body["failure_prediction"] == int(body["failure_probability"] >= THRESHOLD)
    assert body["model_version"] == "7"
    assert body["reasons"] is None


def test_predict_matches_model_directly(client, failure_model):
    expected = failure_model.predict(None, pd.DataFrame([{
        "Type": "L", "Air temperature": 302.5, "Process temperature": 310.8,
        "Rotational speed": 1320.0, "Torque": 55.0, "Tool wear": 90.0}]))
    body = client.post("/predict", json=READING, params={"explain": False}).json()
    assert body["failure_probability"] == pytest.approx(expected["failure_probability"].iloc[0])


@pytest.mark.parametrize("patch", [
    {"type": "X"},                 # unknown machine type
    {"torque": -1},                # out of physical range
    {"air_temperature": "hot"},    # not a number
    {"unexpected": 1},             # extra field
])
def test_invalid_input_is_rejected(client, patch):
    assert client.post("/predict", json={**READING, **patch}).status_code == 422


def test_missing_field_is_rejected(client):
    body = {k: v for k, v in READING.items() if k != "torque"}
    assert client.post("/predict", json=body).status_code == 422


def test_batch_matches_single_predictions(client):
    readings = [READING, {**READING, "type": "M", "torque": 30.0}, {**READING, "tool_wear": 220}]
    batch = client.post("/predict/batch", json={"readings": readings}).json()
    assert len(batch["predictions"]) == 3
    for reading, pred in zip(readings, batch["predictions"]):
        single = client.post("/predict", json=reading, params={"explain": False}).json()
        assert pred["failure_probability"] == pytest.approx(single["failure_probability"])


def test_empty_batch_is_rejected(client):
    assert client.post("/predict/batch", json={"readings": []}).status_code == 422


def test_reasons_when_shap_installed(client):
    pytest.importorskip("shap")
    body = client.post("/predict", json=READING).json()
    assert body["explanation_units"] == "probability"  # random forest
    assert len(body["reasons"]) == 3
    contributions = [abs(r["contribution"]) for r in body["reasons"]]
    assert contributions == sorted(contributions, reverse=True)


def test_batch_scoring_csv(failure_model, small_sample, tmp_path):
    src = small_sample.head(25).assign(machine_id=range(25))
    src.to_csv(tmp_path / "in.csv", index=False)
    n = score_csv(failure_model, tmp_path / "in.csv", tmp_path / "out.csv", chunksize=10)  # 3 chunks
    out = pd.read_csv(tmp_path / "out.csv")
    assert n == 25 and len(out) == 25
    assert list(out["machine_id"]) == list(range(25))  # pass-through columns kept, order kept
    assert {"failure_probability", "failure_prediction"} <= set(out.columns)


def test_batch_scoring_rejects_missing_columns(failure_model, small_sample):
    with pytest.raises(ValueError, match="missing"):
        score_frame(failure_model, small_sample[INPUT_COLUMNS[:-1]])
