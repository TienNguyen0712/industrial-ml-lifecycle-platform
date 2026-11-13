import numpy as np
import pandas as pd

from src.evaluation import CostMatrix
from src.retrain import promotion_gate, split_by_time

COST = CostMatrix()


def noisy_scores(y, noise, seed):
    rng = np.random.default_rng(seed)
    return np.clip(0.7 * y + rng.normal(0.1, noise, len(y)), 0, 1)


def labels(n=1000, rate=0.08, seed=0):
    return (np.random.default_rng(seed).random(n) < rate).astype(int)


def test_gate_promotes_a_clearly_better_challenger():
    y = labels()
    weak = noisy_scores(y, 0.35, 1)             # misses many failures
    strong = y * 0.9 + 0.01                     # separates perfectly
    g = promotion_gate(y, weak, 0.5, strong, 0.5, COST, n_boot=300)
    assert g.promote and "significantly cheaper" in g.reason


def test_gate_keeps_champion_when_models_are_equal():
    y = labels()
    p = noisy_scores(y, 0.2, 1)
    g = promotion_gate(y, p, 0.4, p, 0.4, COST, n_boot=300)
    assert not g.promote and "no significant difference" in g.reason


def test_gate_rejects_a_worse_challenger():
    y = labels()
    strong = y * 0.9 + 0.01
    weak = noisy_scores(y, 0.35, 1)
    g = promotion_gate(y, strong, 0.5, weak, 0.5, COST, n_boot=300)
    assert not g.promote and "MORE expensive" in g.reason


def test_split_by_time_holds_out_the_newest_rows():
    frame = pd.DataFrame({"timestamp": pd.to_datetime(["2026-01-03", "2026-01-01", "2026-01-04", "2026-01-02"]),
                          "x": [3, 1, 4, 2]})
    older, newer = split_by_time(frame, eval_share=0.5)
    assert older.x.tolist() == [1, 2] and newer.x.tolist() == [3, 4]


def test_split_by_time_keeps_file_order_without_timestamp():
    older, newer = split_by_time(pd.DataFrame({"x": range(10)}), eval_share=0.3)
    assert older.x.tolist() == list(range(7)) and newer.x.tolist() == [7, 8, 9]
