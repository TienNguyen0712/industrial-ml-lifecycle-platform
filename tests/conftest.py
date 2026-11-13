import matplotlib

matplotlib.use("Agg")  # no display in CI

import pytest  # noqa: E402

from src.data import load_data  # noqa: E402


@pytest.fixture(scope="session")
def df():
    """The cached AI4I dataset (data/ai4i2020.csv, committed to the repo)."""
    return load_data()


@pytest.fixture(scope="session")
def small_sample(df):
    """~1,500 rows with every failure kept, enough to fit each pipeline in a second or two."""
    fails = df[df["Machine failure"] == 1]
    normal = df[df["Machine failure"] == 0].sample(1200, random_state=0)
    return df.loc[fails.index.union(normal.index)]
