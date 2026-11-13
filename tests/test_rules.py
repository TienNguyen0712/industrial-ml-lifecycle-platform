import numpy as np
from sklearn.model_selection import cross_val_predict

from src.data import split_xy
from src.model import MODELS, FailureModel
from src.rules import PhysicsRules, RulesThenModel, rule_flags


def test_rule_flags_reproduce_documented_failure_modes(df):
    flags = rule_flags(df)
    for mode in ["HDF", "PWF", "OSF"]:
        assert (flags[mode] == df[mode]).all(), mode


def test_physics_rules_flag_exactly_the_rule_failures(df):
    X, _ = split_xy(df)
    p = PhysicsRules().fit(X).predict_proba(X)[:, 1]
    assert set(np.unique(p)) <= {0.0, 1.0}
    assert np.array_equal(p == 1, df[["HDF", "PWF", "OSF"]].any(axis=1).to_numpy())


def test_tool_wear_window_only_adds_alarms(df):
    X, _ = split_xy(df)
    base = PhysicsRules().fit(X).predict_proba(X)[:, 1]
    twf = PhysicsRules(tool_wear_window=True).fit(X).predict_proba(X)[:, 1]
    assert np.all(twf >= base) and twf.sum() > base.sum()


def test_hybrid_is_one_where_rules_fire_and_learns_the_rest(small_sample):
    X, y = split_xy(small_sample)
    hybrid = RulesThenModel(MODELS["tree_eng"]()).fit(X, y)
    p = hybrid.predict_proba(X)[:, 1]
    fired = rule_flags(X).any(axis=1).to_numpy()
    assert np.all(p[fired] == 1.0)
    assert 0 <= p[~fired].min() and p[~fired].max() <= 1


def test_rule_models_work_with_cv_and_the_serving_wrapper(small_sample):
    X, y = split_xy(small_sample)
    for name in ["rules", "rules_rf"]:
        oof = cross_val_predict(MODELS[name](), X, y, cv=3, method="predict_proba")[:, 1]
        assert oof.shape == (len(X),)
        out = FailureModel(MODELS[name]().fit(X, y), threshold=0.5).predict(None, X.head(5))
        assert list(out.columns) == ["failure_probability", "failure_prediction"]
