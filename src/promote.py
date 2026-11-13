"""List registered model versions and move an alias (e.g. champion) to a chosen version.

Examples (run from the project root):
    python -m src.promote                       # list versions with their metrics
    python -m src.promote --version 3           # point 'champion' at version 3
    python -m src.promote --version 3 --alias challenger

After moving the alias, restart `mlflow models serve -m "models:/<name>@champion"`
so the server loads the new version.
"""
import argparse
import os

import mlflow
from mlflow.tracking import MlflowClient

from src.train import DEFAULT_TRACKING_URI, REGISTERED_MODEL

# test_expected_cost / test_brier exist only for runs logged with the cost-aware train.py (shown as nan otherwise)
METRICS = ["test_expected_cost", "test_pr_auc", "test_f1", "test_recall", "test_precision", "test_brier"]


def list_versions(client: MlflowClient):
    model = client.get_registered_model(REGISTERED_MODEL)
    aliases = {}
    for alias, version in (model.aliases or {}).items():
        aliases.setdefault(str(version), []).append(alias)

    versions = client.search_model_versions(f"name='{REGISTERED_MODEL}'")
    print(f"{'ver':>4}  {'model':<15}{'threshold':>10}  " + "  ".join(f"{m:>18}" for m in METRICS) + "  aliases")
    for v in sorted(versions, key=lambda v: int(v.version)):
        run = client.get_run(v.run_id)
        vals = "  ".join(f"{run.data.metrics.get(m, float('nan')):>18.4f}" for m in METRICS)
        print(f"{v.version:>4}  {run.data.params.get('model', '?'):<15}"
              f"{run.data.params.get('threshold', '?'):>10}  {vals}  {', '.join(aliases.get(str(v.version), []))}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", help="model version to point the alias at")
    ap.add_argument("--alias", default="champion")
    args = ap.parse_args()

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    client = MlflowClient()

    if args.version:
        client.set_registered_model_alias(REGISTERED_MODEL, args.alias, args.version)
        print(f"Alias '{args.alias}' -> {REGISTERED_MODEL} version {args.version}\n")
    list_versions(client)


if __name__ == "__main__":
    main()
