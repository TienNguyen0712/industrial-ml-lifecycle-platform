"""Prediction log: every prediction the API makes, so monitoring and retraining run on real traffic.

One CSV per UTC day in PREDICTION_LOG_DIR (default `prediction_logs/`; set it to an empty string to disable).
Each row holds a request_id, which the API returns to the caller. When the outcome is known (failures are
confirmed days later), a labels file `request_id,Machine failure` is joined back with `attach_labels`.

    logs = load_logs("prediction_logs", since="2026-11-01")
    labelled = attach_labels(logs, pd.read_csv("labels.csv"))
"""
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.data import INPUT_COLUMNS, TARGET

LOG_COLUMNS = ["request_id", "timestamp", "model_version", "threshold", *INPUT_COLUMNS,
               "failure_probability", "failure_prediction"]


class PredictionLogger:
    def __init__(self, directory: Path | str | None):
        self.directory = Path(directory) if directory else None
        self._lock = threading.Lock()  # FastAPI runs sync endpoints in a thread pool

    @classmethod
    def from_env(cls) -> "PredictionLogger":
        return cls(os.environ.get("PREDICTION_LOG_DIR", "prediction_logs"))

    def log(self, X: pd.DataFrame, out: pd.DataFrame, model_version: str | None, threshold: float) -> list[str]:
        """Append one row per prediction; returns the request ids. Never raises: a full disk must not stop
        the service from answering, so failures are reported and the prediction is still returned."""
        ids = [uuid.uuid4().hex for _ in range(len(X))]
        if self.directory is None:
            return ids
        now = datetime.now(timezone.utc)
        rows = X[INPUT_COLUMNS].reset_index(drop=True).assign(
            request_id=ids, timestamp=now.isoformat(timespec="milliseconds"), model_version=model_version,
            threshold=threshold, failure_probability=out["failure_probability"].to_numpy(),
            failure_prediction=out["failure_prediction"].to_numpy())[LOG_COLUMNS]
        path = self.directory / f"predictions_{now:%Y-%m-%d}.csv"
        try:
            with self._lock:
                self.directory.mkdir(parents=True, exist_ok=True)
                rows.to_csv(path, mode="a", header=not path.exists(), index=False)
        except OSError as e:
            print(f"prediction log write failed ({path}): {e}")
        return ids


def load_logs(directory: Path | str, since: str | None = None) -> pd.DataFrame:
    """All logged predictions, oldest first; `since` is an ISO date or timestamp (UTC)."""
    files = sorted(Path(directory).glob("predictions_*.csv"))
    if not files:
        raise FileNotFoundError(f"no predictions_*.csv in {directory}")
    logs = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    logs["timestamp"] = pd.to_datetime(logs["timestamp"], utc=True)
    if since:
        logs = logs[logs["timestamp"] >= pd.Timestamp(since, tz="UTC")]
    return logs.sort_values("timestamp", kind="mergesort").reset_index(drop=True)


def attach_labels(logs: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Left-join confirmed outcomes on request_id. Rows without a label yet keep TARGET = NaN."""
    if not {"request_id", TARGET} <= set(labels.columns):
        raise ValueError(f"labels need columns request_id and {TARGET!r}")
    labels = labels[["request_id", TARGET]].drop_duplicates("request_id", keep="last")
    return logs.drop(columns=[TARGET], errors="ignore").merge(labels, on="request_id", how="left")
