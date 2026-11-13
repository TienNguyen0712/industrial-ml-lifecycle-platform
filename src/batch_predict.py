"""Offline batch scoring: CSV of sensor readings in, same CSV with predictions appended out.

Examples (run from the project root):
    python -m src.batch_predict --input data/new_readings.csv --output predictions.csv
    python -m src.batch_predict --input data/ai4i2020.csv --output scored.csv \
        --model-uri models:/machine-failure-classifier/3

The input needs the six model columns (Type, Air temperature, Process temperature, Rotational speed, Torque,
Tool wear); other columns (ids, timestamps) are passed through unchanged. Rows are scored in chunks so large
files do not need to fit in memory twice.
"""
import argparse
from pathlib import Path

import pandas as pd

from src.data import INPUT_COLUMNS


def score_frame(model, df: pd.DataFrame) -> pd.DataFrame:
    """`model` is a FailureModel (or anything with .predict(context, df) returning the two output columns)."""
    missing = [c for c in INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"input is missing columns: {missing}")
    bad_type = ~df["Type"].isin(["L", "M", "H"])
    if bad_type.any():
        raise ValueError(f"unknown Type in rows {df.index[bad_type][:10].tolist()} (expected L, M or H)")
    out = model.predict(None, df[INPUT_COLUMNS])
    return df.join(out.set_index(df.index))


def score_csv(model, input_path: Path, output_path: Path, chunksize: int = 50_000) -> int:
    """Score `input_path` chunk by chunk into `output_path`; returns the number of rows written."""
    n = 0
    for i, chunk in enumerate(pd.read_csv(input_path, chunksize=chunksize)):
        scored = score_frame(model, chunk)
        scored.to_csv(output_path, mode="w" if i == 0 else "a", header=i == 0, index=False)
        n += len(scored)
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--model-uri", help="default: $MODEL_URI or models:/machine-failure-classifier@champion")
    ap.add_argument("--chunksize", type=int, default=50_000)
    args = ap.parse_args()

    from src.api import load_model

    loaded = load_model(args.model_uri)
    n = score_csv(loaded.model, args.input, args.output, args.chunksize)
    print(f"Scored {n} rows with {loaded.uri} (version {loaded.version}, threshold {loaded.model.threshold:.3f})"
          f" -> {args.output}")


if __name__ == "__main__":
    main()
