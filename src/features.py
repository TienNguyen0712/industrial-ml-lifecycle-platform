"""Physics-based features derived from the AI4I failure-mode definitions."""
import numpy as np
import pandas as pd

# Overstrain limit [min*Nm] per machine type (AI4I documentation, OSF failure mode)
OSF_LIMIT = {"L": 11000, "M": 12000, "H": 13000}

ENGINEERED = ["Temp diff", "Power", "Strain", "Strain ratio"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # HDF: heat dissipation fails when temp diff < 8.6 K and speed < 1380 rpm
    df["Temp diff"] = df["Process temperature"] - df["Air temperature"]
    # PWF: power outside [3500, 9000] W
    df["Power"] = df["Torque"] * df["Rotational speed"] * 2 * np.pi / 60
    # OSF: tool wear x torque above a type-dependent limit
    df["Strain"] = df["Tool wear"] * df["Torque"]
    df["Strain ratio"] = df["Strain"] / df["Type"].map(OSF_LIMIT)
    return df
