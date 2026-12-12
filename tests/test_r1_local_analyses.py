"""src/xai_stats.py, src/leakage_table.py and src/data/match_validation.py on small synthetic inputs."""
import numpy as np
import pandas as pd

from src import leakage_table as L
from src import xai_stats as X
from src.data import match_validation as MV


def test_group_boot_mean_and_ci():
    rng = np.random.default_rng(0)
    v = np.r_[np.zeros(50), np.ones(50)]
    g = np.repeat(np.arange(10), 10)
    est, lo, hi = X.group_boot(v, g, rng, 2000)
    assert est == 0.5 and lo < 0.5 < hi and lo >= 0 and hi <= 1


def test_clustered_wilcoxon_uses_one_value_per_group():
    diff = np.r_[np.full(100, 0.5), np.full(5, -0.1)]
    groups = np.r_[np.zeros(100), np.arange(1, 6)]           # one big group dominates per image, not per group
    p, n = X.clustered_wilcoxon(diff, groups)
    assert n == 6 and p > 0.2


def test_random_split_reproduces_dataset_function():
    paths = [f"B/x ({i}).jpg" for i in range(30)] + [f"A/y ({i}).jpg" for i in range(20)]
    s = L.random_split(paths, seed=42)
    order = L.imagefolder_order(paths)
    idx = np.random.RandomState(42).permutation(50)
    assert (s.loc[[order[i] for i in idx[:35]]] == "train").all()
    assert order[0].startswith("A/") and (s == "test").sum() == 50 - 35 - 7


def test_leakage_diagnostics():
    spec = pd.DataFrame({"path": list("abcdef"), "capture_session": [1, 1, 2, 3, 4, 4], "session": [10, 10, 10, 11, 12, 12]}).set_index("path")
    split = pd.Series(["train", "test", "test", "test", "train", "val"], index=spec.index)
    pairs = pd.DataFrame({"a": ["b", "c"], "b": ["a", "a"], "inliers": [40, 12]})
    d = L.diagnostics(split, spec, pairs)
    assert d["n_test"] == 3
    assert np.isclose(d["same_capture_session_in_train"], 1 / 3)
    assert np.isclose(d["specimen_group_in_train"], 2 / 3)
    assert np.isclose(d["direct_match_ge30"], 1 / 3)


def test_pool_stats():
    df = pd.DataFrame({"pool": ["same_class"] * 3 + ["other_class"] * 3, "query": list("abcabc"),
                       "inliers": [50, 25, 3, 20, 4, 3], "cosine": [0.9, 0.8, 0.7, 0.75, 0.6, 0.65]})
    s = MV.pool_stats(df).set_index("pool")
    assert s.loc["other_class", "max_inliers"] == 20 and s.loc["other_class", "pairs_ge_20"] == 1
    assert s.loc["same_class", "pairs_ge_30"] == 1
