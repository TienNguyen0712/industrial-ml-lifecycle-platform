"""Send sensor readings to a model served with `mlflow models serve` and print the result.

Examples (run from the project root, with the server already running):
    python -m src.predict_client
    python -m src.predict_client --url http://127.0.0.1:5001/invocations
    python -m src.predict_client --csv data/new_readings.csv

The CSV must contain the six input columns:
    Type, Air temperature, Process temperature, Rotational speed, Torque, Tool wear
"""
import argparse
import json
import urllib.error
import urllib.request

import pandas as pd

from src.data import INPUT_COLUMNS, NUMERIC_INPUTS

DEFAULT_URL = "http://127.0.0.1:5001/invocations"

# A few hand-made readings: one normal, and cases near the HDF / PWF / OSF failure conditions
SAMPLE = pd.DataFrame(
    [
        ["M", 298.1, 308.6, 1551, 42.8, 0],      # normal
        ["L", 302.5, 310.8, 1320, 55.0, 90],     # temp diff < 8.6 K and slow: heat dissipation risk
        ["L", 300.0, 310.0, 2800, 8.0, 50],      # very low torque at high speed: power out of range
        ["L", 299.0, 309.5, 1400, 60.0, 210],    # high wear x torque on an L machine: overstrain
    ],
    columns=INPUT_COLUMNS,
)


def predict(df: pd.DataFrame, url: str = DEFAULT_URL) -> pd.DataFrame:
    df = df[INPUT_COLUMNS].copy()
    # Send numbers as floats so they match the model signature (double)
    df[NUMERIC_INPUTS] = df[NUMERIC_INPUTS].astype("float64")
    payload = {"dataframe_split": json.loads(df.to_json(orient="split", index=False))}

    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise SystemExit(f"Server returned {e.code}: {e.read().decode('utf-8', 'replace')}")
    except urllib.error.URLError as e:
        raise SystemExit(f"Cannot reach {url} ({e.reason}). Is `mlflow models serve` running?")

    return df.join(pd.DataFrame(body["predictions"], index=df.index))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--csv", help="CSV file with the six input columns; defaults to built-in samples")
    args = ap.parse_args()

    df = pd.read_csv(args.csv) if args.csv else SAMPLE
    result = predict(df, args.url)
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
