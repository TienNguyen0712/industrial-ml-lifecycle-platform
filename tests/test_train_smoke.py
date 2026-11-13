"""End-to-end: train.py logs + registers a model, and that model loads and predicts in a clean process.

The load runs in a subprocess started from a temp folder, so the project's `src/` is NOT importable there.
It can only succeed if the pickled model refers to `src.*` and MLflow ships `src/` inside the model
(code_paths) - exactly what broke the first registered versions.
"""
import json
import subprocess
import sys

import pytest

from src import train

pytestmark = pytest.mark.slow

LOAD_AND_PREDICT = """
import json, sys
import mlflow
import pandas as pd
mlflow.set_tracking_uri(sys.argv[1])
model = mlflow.pyfunc.load_model("models:/machine-failure-classifier@champion")
X = pd.DataFrame(json.loads(sys.argv[2]))
out = model.predict(X)
print(json.dumps({"columns": list(out.columns), "n": len(out),
                  "proba_ok": bool(out["failure_probability"].between(0, 1).all())}))
"""


def test_train_register_and_load_in_clean_process(tmp_path, monkeypatch, capsys):
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    monkeypatch.setenv("MLFLOW_ARTIFACT_LOCATION", (tmp_path / "artifacts").as_uri())
    monkeypatch.setattr(sys, "argv", ["train", "--model", "xgb_eng", "--n-boot", "20", "--alias", "champion"])

    train.main()
    log = capsys.readouterr().out
    assert "Registered machine-failure-classifier version 1" in log
    assert "Alias 'champion' -> version 1" in log

    sample = {
        "Type": ["M", "L"],
        "Air temperature": [298.1, 302.5],
        "Process temperature": [308.6, 310.8],
        "Rotational speed": [1551.0, 1320.0],
        "Torque": [42.8, 55.0],
        "Tool wear": [0.0, 90.0],
    }
    result = subprocess.run([sys.executable, "-c", LOAD_AND_PREDICT, tracking_uri, json.dumps(sample)],
                            cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-3000:]
    out = json.loads(result.stdout.strip().splitlines()[-1])
    assert out == {"columns": ["failure_probability", "failure_prediction"], "n": 2, "proba_ok": True}

    # Close the loop on the same store: drifted, labelled production data -> challenger -> gate -> registry
    from mlflow.tracking import MlflowClient

    from src import retrain
    from src.simulate_drift import apply_scenario, reference_and_current

    ref, cur = reference_and_current()
    ref.to_csv(tmp_path / "reference.csv", index=False)
    apply_scenario(cur, "cooling_degradation").to_csv(tmp_path / "current.csv", index=False)
    decision_path = tmp_path / "decision.json"
    monkeypatch.setattr(sys, "argv", [
        "retrain", "--labelled", str(tmp_path / "current.csv"), "--reference", str(tmp_path / "reference.csv"),
        "--n-boot", "200", "--force", "--out", str(decision_path)])
    retrain.main()

    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    assert decision["action"] in {"promote", "keep"}
    assert decision["challenger_version"] == 2
    assert decision["n_eval"] == 500 and decision["n_production_rows"] == 500
    client = MlflowClient()
    assert client.get_model_version_by_alias("machine-failure-classifier", "challenger").version in ("2", 2)
    expected_champion = 2 if decision["action"] == "promote" else 1
    assert int(client.get_model_version_by_alias("machine-failure-classifier", "champion").version) == \
        expected_champion
