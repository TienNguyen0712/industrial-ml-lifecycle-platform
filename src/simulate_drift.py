"""Simulate production data drift, with labels that follow the physics.

The HDF, PWF and OSF failure modes in AI4I are deterministic rules on the sensor values (they reproduce the
dataset labels on all 10,000 rows), so after shifting the inputs we can re-derive what would really fail.
TWF (random tool failure in a 200-240 min wear window) and RNF (0.1% random) are kept from the original rows.

Scenarios (severity scales every shift; 1.0 = the default size below):
    none                 no change: sampling noise only, the false-alarm check for the monitor
    cooling_degradation  air temperature +2 K at constant process temperature -> smaller temp diff -> more HDF
    spindle_wear         torque +15%, rotational speed -5%                    -> more OSF / PWF
    maintenance_lapse    tools replaced 40 min later (tool wear +40)          -> more OSF
    product_mix          60% of products become high-quality (H) variants     -> higher OSF limit, fewer failures
    sensor_fault         torque sensor noisy (sd 10 Nm) on 30% of rows; the machine itself is unchanged, so the
                         labels are NOT re-derived: inputs drift, reality does not

Reference and current come from the held-out test rows of the random split (data.train_test), so the champion
model has never trained on either. They are two stratified halves of those rows.

Example (run from the project root):
    python -m src.simulate_drift --scenario cooling_degradation --out-dir monitoring_data
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import SUBTYPES, TARGET, load_data, train_test
from src.rules import rule_flags

SCENARIOS = ["none", "cooling_degradation", "spindle_wear", "maintenance_lapse", "product_mix", "sensor_fault"]


def apply_failure_rules(original: pd.DataFrame, shifted: pd.DataFrame) -> pd.DataFrame:
    """Re-derive HDF / PWF / OSF and Machine failure for `shifted`, keeping TWF, RNF and unexplained failures."""
    out = shifted.copy()
    out[["HDF", "PWF", "OSF"]] = rule_flags(out)[["HDF", "PWF", "OSF"]]

    # Failures the rules do not explain (RNF-only, or labelled failure with no mode) stay as they were
    rule_modes = ["TWF", "HDF", "PWF", "OSF"]
    unexplained = (original[TARGET] == 1) & ~original[rule_modes].any(axis=1)
    out[TARGET] = (out[rule_modes].any(axis=1) | unexplained).astype(int)
    return out


def apply_scenario(df: pd.DataFrame, scenario: str, severity: float = 1.0, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = df.copy()
    if scenario == "none":
        return out
    if scenario == "cooling_degradation":
        out["Air temperature"] += 2.0 * severity
    elif scenario == "spindle_wear":
        out["Torque"] *= 1 + 0.15 * severity
        out["Rotational speed"] *= 1 - 0.05 * severity
    elif scenario == "maintenance_lapse":
        out["Tool wear"] += 40.0 * severity
    elif scenario == "product_mix":
        flip = rng.random(len(out)) < min(1.0, 0.6 * severity)
        out.loc[flip, "Type"] = "H"
    elif scenario == "sensor_fault":
        noisy = rng.random(len(out)) < min(1.0, 0.3 * severity)
        out.loc[noisy, "Torque"] = (out.loc[noisy, "Torque"] + rng.normal(0, 10, noisy.sum())).clip(lower=0)
        return out  # the machine is fine; only the measurement is wrong
    else:
        raise ValueError(f"unknown scenario {scenario!r}; choose from {SCENARIOS}")
    return apply_failure_rules(df, out)


def reference_and_current(df: pd.DataFrame | None = None, seed: int = 0):
    """Two stratified halves of the random-split test rows (never seen by a model trained on that split)."""
    from sklearn.model_selection import train_test_split

    df = load_data() if df is None else df
    test_rows = df.loc[train_test(df, "random")[1].index]
    ref, cur = train_test_split(test_rows, test_size=0.5, random_state=seed, stratify=test_rows[TARGET])
    return ref.sort_index(), cur.sort_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", choices=SCENARIOS, default="cooling_degradation")
    ap.add_argument("--severity", type=float, default=1.0)
    ap.add_argument("--out-dir", type=Path, default=Path("monitoring_data"))
    args = ap.parse_args()

    ref, cur = reference_and_current()
    shifted = apply_scenario(cur, args.scenario, args.severity)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ref.to_csv(args.out_dir / "reference.csv", index=False)
    path = args.out_dir / f"current_{args.scenario}.csv"
    shifted.to_csv(path, index=False)

    print(f"reference: {len(ref)} rows, failure rate {ref[TARGET].mean():.3%} -> {args.out_dir / 'reference.csv'}")
    print(f"current ({args.scenario}, severity {args.severity:g}): {len(shifted)} rows, failure rate "
          f"{cur[TARGET].mean():.3%} -> {shifted[TARGET].mean():.3%} -> {path}")
    print("failures by mode after the shift:", shifted[SUBTYPES].sum().to_dict())


if __name__ == "__main__":
    main()
