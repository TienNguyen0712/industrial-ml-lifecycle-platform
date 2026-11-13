"""Copy a registered model out of the MLflow store into a self-contained folder (for the Docker image).

The local store records absolute host paths (file:///C:/...), which do not exist inside a container, so the
image ships the model files themselves instead of the registry.

Examples (run from the project root):
    python -m src.export_model                       # champion -> model_export/
    python -m src.export_model --alias challenger --out model_export
"""
import argparse
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

from src.train import DEFAULT_TRACKING_URI, REGISTERED_MODEL


def export(alias: str, out: Path) -> dict:
    client = MlflowClient()
    mv = client.get_model_version_by_alias(REGISTERED_MODEL, alias)
    uri = f"models:/{REGISTERED_MODEL}@{alias}"

    if out.exists() and any(out.iterdir()) and not (out / "model_info.json").exists():
        raise SystemExit(f"{out} exists and is not a previous export; choose another --out or remove it yourself.")

    with tempfile.TemporaryDirectory() as tmp:
        local = Path(mlflow.artifacts.download_artifacts(artifact_uri=uri, dst_path=tmp))
        model_dir = next((p.parent for p in local.rglob("MLmodel")), None)
        if model_dir is None:
            raise SystemExit(f"No MLmodel file found in the download of {uri}")
        if out.exists():
            shutil.rmtree(out)
        shutil.copytree(model_dir, out)

    run = client.get_run(mv.run_id)
    info = {
        "name": REGISTERED_MODEL, "alias": alias, "version": mv.version, "run_id": mv.run_id,
        "run_name": run.info.run_name, "threshold": run.data.params.get("threshold"),
        "test_expected_cost": run.data.metrics.get("test_expected_cost"),
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out / "model_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--alias", default="champion")
    ap.add_argument("--out", type=Path, default=Path("model_export"))
    args = ap.parse_args()

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    info = export(args.alias, args.out)
    print(f"Exported {info['name']} v{info['version']} ({info['run_name']}, alias '{args.alias}') -> {args.out}")


if __name__ == "__main__":
    main()
