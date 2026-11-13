"""REST API for the machine-failure model (FastAPI).

Run locally (from the project root, with a `champion` model in mlflow.db):
    uvicorn src.api:app --port 8000
    open http://127.0.0.1:8000/docs

Environment:
    MODEL_URI            model to serve: "models:/machine-failure-classifier@champion" (default), a version
                         ("models:/machine-failure-classifier/3") or a local folder made by src.export_model
                         (used by the Docker image).
    MLFLOW_TRACKING_URI  registry to resolve models:/ URIs (default: sqlite:///<project>/mlflow.db).
    PREDICTION_LOG_DIR   where every prediction is logged (default prediction_logs/; empty = off).

Endpoints:
    GET  /health         model URI, version, decision threshold
    POST /predict        one reading -> probability, decision, top reasons (SHAP)
    POST /predict/batch  up to 10,000 readings in one call (reasons off by default: SHAP is the slow part)
"""
import json
import os
import re
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from src.explain import Explainer
from src.prediction_log import PredictionLogger

DEFAULT_MODEL_URI = "models:/machine-failure-classifier@champion"
MAX_BATCH = 10_000


# ---------------------------------------------------------------- schemas

class SensorReading(BaseModel):
    """One machine cycle. Ranges are generous physical limits, not the training range."""
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [{
        "type": "L", "air_temperature": 302.5, "process_temperature": 310.8,
        "rotational_speed": 1320, "torque": 55.0, "tool_wear": 90}]})

    type: Literal["L", "M", "H"] = Field(description="Product quality variant (low / medium / high)")
    air_temperature: float = Field(ge=250, le=350, description="Air temperature [K]")
    process_temperature: float = Field(ge=250, le=380, description="Process temperature [K]")
    rotational_speed: float = Field(gt=0, le=5000, description="Rotational speed [rpm]")
    torque: float = Field(ge=0, le=200, description="Torque [Nm]")
    tool_wear: float = Field(ge=0, le=500, description="Tool wear [min]")

    def to_row(self) -> dict:
        """Column names the model was trained on."""
        return {"Type": self.type, "Air temperature": self.air_temperature,
                "Process temperature": self.process_temperature, "Rotational speed": self.rotational_speed,
                "Torque": self.torque, "Tool wear": self.tool_wear}


class Reason(BaseModel):
    feature: str
    value: float = Field(description="Feature value in physical units")
    contribution: float = Field(description="SHAP value; positive pushes towards failure")


class Prediction(BaseModel):
    request_id: str = Field(description="Key for reporting the real outcome later (see src/prediction_log.py)")
    failure_probability: float
    failure_prediction: int = Field(description="1 = flag for inspection (probability >= threshold)")
    reasons: list[Reason] | None = None


class SinglePrediction(Prediction):
    model_version: str | None
    threshold: float
    explanation_units: str | None = None


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    readings: list[SensorReading] = Field(min_length=1, max_length=MAX_BATCH)


class BatchResponse(BaseModel):
    model_version: str | None
    threshold: float
    explanation_units: str | None = None
    predictions: list[Prediction]


class Health(BaseModel):
    status: str
    model_uri: str
    model_version: str | None
    threshold: float
    explanations: bool


# ---------------------------------------------------------------- model loading

@dataclass
class LoadedModel:
    model: object          # src.model.FailureModel: .pipeline, .threshold, .predict(context, df)
    uri: str
    version: str | None
    explainer: Explainer | None

    def predict(self, readings: list[SensorReading], explain: bool,
                logger: PredictionLogger | None = None) -> list[Prediction]:
        X = pd.DataFrame([r.to_row() for r in readings])
        out = self.model.predict(None, X)
        reasons = self.explainer.top_reasons(X) if explain and self.explainer else [None] * len(X)
        ids = (logger or PredictionLogger(None)).log(X, out, self.version, float(self.model.threshold))
        return [Prediction(request_id=i, failure_probability=float(p), failure_prediction=int(d), reasons=r)
                for i, p, d, r in zip(ids, out["failure_probability"], out["failure_prediction"], reasons)]


def resolve_version(uri: str) -> str | None:
    """Registry version behind a models:/ URI, or the version recorded by src.export_model."""
    if m := re.fullmatch(r"models:/([^/@]+)@(.+)", uri):
        from mlflow.tracking import MlflowClient

        return str(MlflowClient().get_model_version_by_alias(m[1], m[2]).version)
    if m := re.fullmatch(r"models:/([^/@]+)/(\d+)", uri):
        return m[2]
    if "://" not in uri and (info := Path(uri) / "model_info.json").exists():
        return str(json.loads(info.read_text(encoding="utf-8")).get("version"))
    return None


def load_model(uri: str | None = None) -> LoadedModel:
    import mlflow

    from src.train import DEFAULT_TRACKING_URI

    uri = uri or os.environ.get("MODEL_URI", DEFAULT_MODEL_URI)
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    model = mlflow.pyfunc.load_model(uri).unwrap_python_model()
    # Training uses n_jobs=-1; for 1-row requests the per-call thread-pool start-up dominates latency
    # (measured: p50 213 ms with n_jobs=-1). Concurrency comes from the server's worker threads instead.
    clf = getattr(model.pipeline, "named_steps", {}).get("classifier")
    if clf is not None and "n_jobs" in clf.get_params():  # a decision tree has no n_jobs
        clf.set_params(n_jobs=1)
    return LoadedModel(model=model, uri=uri, version=resolve_version(uri),
                       explainer=Explainer.maybe(model.pipeline))


# ---------------------------------------------------------------- app

def create_app(loader=load_model, logger: PredictionLogger | None = None) -> FastAPI:
    """`loader` returns a LoadedModel; tests pass a stub so they need no MLflow store.
    `logger` defaults to PredictionLogger.from_env() (PREDICTION_LOG_DIR)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model = loader()  # fail fast: a container without a model should not report healthy
        app.state.logger = logger or PredictionLogger.from_env()
        yield

    app = FastAPI(title="Machine failure prediction", version="0.1.0", lifespan=lifespan,
                  description="Cost-aware failure prediction for the AI4I 2020 milling process.")

    def current(request: Request) -> LoadedModel:
        return request.app.state.model

    # Plain `def` endpoints: prediction is CPU-bound, FastAPI runs them in a thread pool.
    @app.get("/health", response_model=Health)
    def health(request: Request):
        m = current(request)
        return Health(status="ok", model_uri=m.uri, model_version=m.version,
                      threshold=float(m.model.threshold), explanations=m.explainer is not None)

    @app.post("/predict", response_model=SinglePrediction)
    def predict(reading: SensorReading, request: Request,
                explain: bool = Query(True, description="include the top 3 SHAP reasons")):
        m = current(request)
        p = m.predict([reading], explain, request.app.state.logger)[0]
        return SinglePrediction(**p.model_dump(), model_version=m.version, threshold=float(m.model.threshold),
                                explanation_units=m.explainer.units if explain and m.explainer else None)

    @app.post("/predict/batch", response_model=BatchResponse)
    def predict_batch(body: BatchRequest, request: Request,
                      explain: bool = Query(False, description="include SHAP reasons (slower)")):
        m = current(request)
        return BatchResponse(model_version=m.version, threshold=float(m.model.threshold),
                             explanation_units=m.explainer.units if explain and m.explainer else None,
                             predictions=m.predict(body.readings, explain, request.app.state.logger))

    return app


app = create_app()
