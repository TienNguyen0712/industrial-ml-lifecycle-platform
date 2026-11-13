"""Load the AI4I 2020 Predictive Maintenance dataset (UCI id 601), cached locally."""
from pathlib import Path

import pandas as pd

CACHE_PATH = Path(__file__).resolve().parents[1] / "data" / "ai4i2020.csv"

INPUT_COLUMNS = [
    "Type",
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
]

NUMERIC_INPUTS = INPUT_COLUMNS[1:]
TARGET = "Machine failure"
SUBTYPES = ["TWF", "HDF", "PWF", "OSF", "RNF"]


def load_data(cache_path: Path = CACHE_PATH) -> pd.DataFrame:
    """Return features + targets in one DataFrame; download from UCI on first use."""
    if cache_path.exists():
        return pd.read_csv(cache_path)

    from ucimlrepo import fetch_ucirepo

    ds = fetch_ucirepo(id=601)
    df = pd.concat([ds.data.features, ds.data.targets], axis=1)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False)
    return df


def split_xy(df: pd.DataFrame):
    """Model inputs (numeric columns as float, so the serving schema accepts any number) and target."""
    X = df[INPUT_COLUMNS].copy()
    X[NUMERIC_INPUTS] = X[NUMERIC_INPUTS].astype("float64")
    return X, df[TARGET].astype(int)


TEST_SIZE = 0.2
SPLIT_SEED = 42
SPLITS = ("random", "time")


def train_test(df: pd.DataFrame, split: str = "random"):
    """The train/test splits used everywhere (train.py, compare.py, notebooks), so test rows match across
    runs and models can be compared row by row. Returns X_train, X_test, y_train, y_test.

    - "random": stratified random 80/20 (rows from all periods on both sides).
    - "time":   first 80% of rows for training, last 20% as test. The dataset has no timestamp, but row
                order behaves like time: air temperature is a random walk (lag-1 autocorrelation 0.999)
                and tool wear grows row by row, resetting when the tool is replaced. This is the honest
                setting for deployment: train on the past, score the future. The failure rate drops from
                3.75% in the first 80% to 1.95% in the last 20%, so expect lower scores than "random".
    """
    X, y = split_xy(df)
    if split == "random":
        from sklearn.model_selection import train_test_split

        return train_test_split(X, y, test_size=TEST_SIZE, random_state=SPLIT_SEED, stratify=y)
    if split == "time":
        cut = int(len(X) * (1 - TEST_SIZE))
        return X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]
    raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
