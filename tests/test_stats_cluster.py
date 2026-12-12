"""Unit tests for src/stats/cluster.py: each test can fail for the reason it names."""
import numpy as np
import pytest
from sklearn.metrics import cohen_kappa_score, f1_score, roc_auc_score

from src.stats import cluster as C


def test_metrics_match_sklearn():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    p = np.clip(y * 0.4 + rng.random(300) * 0.6, 0, 1)
    m = C.metrics(y, p)
    pred = (p > 0.5).astype(int)
    assert m["macro_f1"] == pytest.approx(f1_score(y, pred, average="macro"))
    assert m["accuracy"] == pytest.approx((pred == y).mean())
    assert C.roc_auc(y, p) == pytest.approx(roc_auc_score(y, p))


def test_roc_auc_handles_ties_like_sklearn():
    y = np.array([0, 0, 1, 1, 0, 1, 1, 0])
    p = np.array([0.2, 0.5, 0.5, 0.9, 0.5, 0.2, 0.7, 0.1])
    assert C.roc_auc(y, p) == pytest.approx(roc_auc_score(y, p))


def test_tie_at_half_counts_as_fresh():
    assert C.metrics(np.array([0, 1]), np.array([0.5, 0.5]))["spoiled_recall"] == 0.0


def test_durkalski_hand_computed():
    # 3 groups; d_k = (only B correct) - (only A correct) per group = +2, +1, -1 -> X2 = (2)^2 / (4+1+1) = 4/6
    ok_a = np.array([0, 0, 1, 1,   0, 1,   1, 1], bool)
    ok_b = np.array([1, 1, 1, 1,   1, 1,   0, 1], bool)
    groups = np.array([0, 0, 0, 0, 1, 1, 2, 2])
    x2, p, d_k, n_k = C.durkalski(ok_a, ok_b, groups)
    assert list(d_k) == [2, 1, -1] and list(n_k) == [4, 2, 2]
    assert x2 == pytest.approx(4 / 6)
    assert 0.4 < p < 0.42                       # chi2.sf(0.667, 1) = 0.414


def test_durkalski_equals_mcnemar_when_every_image_is_its_own_group():
    # With singleton clusters, d_k in {-1, 0, 1}: X2 = (c - b)^2 / (b + c), the uncorrected McNemar statistic
    rng = np.random.default_rng(0)
    ok_a, ok_b = rng.random(200) > 0.3, rng.random(200) > 0.4
    b, c = int((ok_a & ~ok_b).sum()), int((~ok_a & ok_b).sum())
    x2, _, _, _ = C.durkalski(ok_a, ok_b, np.arange(200))
    assert x2 == pytest.approx((c - b) ** 2 / (b + c))


def test_paired_comparison_difference_and_ci():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 400)
    groups = np.repeat(np.arange(40), 10)
    pa = np.where(rng.random(400) < 0.8, y, 1 - y).astype(float)     # ~80% accurate
    pb = np.where(rng.random(400) < 0.95, y, 1 - y).astype(float)    # ~95% accurate
    r = C.paired_comparison(y, pa, pb, groups, np.random.default_rng(0), n_boot=2000)
    assert r["acc_diff"] == pytest.approx(((pb > 0.5) == y).mean() - ((pa > 0.5) == y).mean())
    assert r["acc_diff_ci_lo"] < r["acc_diff"] < r["acc_diff_ci_hi"]
    assert r["acc_diff_ci_lo"] > 0 and r["p_mcnemar_clustered"] < 0.01
    assert r["n_groups"] == 40


def test_group_bootstrap_is_wider_than_image_bootstrap_for_clustered_errors():
    # Errors concentrated in whole groups: resampling groups must give a wider interval than resampling images
    y = np.tile([0, 1], 200)
    groups = np.repeat(np.arange(20), 20)
    p = y.astype(float).copy()
    bad = np.isin(groups, [0, 1, 2])
    p[bad] = 1 - p[bad]
    lo_g, hi_g = C.boot_ci(y, p, groups, "accuracy", np.random.default_rng(0), 1000)
    lo_i, hi_i = C.boot_ci(y, p, np.arange(400), "accuracy", np.random.default_rng(0), 1000)
    assert (hi_g - lo_g) > 2 * (hi_i - lo_i)


def test_seed_summary_t_interval():
    s = C.seed_summary([0.80, 0.82, 0.84, 0.86, 0.88])
    assert s["mean"] == pytest.approx(0.84)
    assert s["sd"] == pytest.approx(np.std([0.80, 0.82, 0.84, 0.86, 0.88], ddof=1))
    half = 2.7764451051977987 * s["sd"] / np.sqrt(5)                 # t(0.975, 4)
    assert s["ci_hi"] - s["mean"] == pytest.approx(half)
    assert C.seed_summary([0.9])["n_seeds"] == 1 and np.isnan(C.seed_summary([0.9])["sd"])
    assert C.seed_summary([0.8, float("nan"), 0.9])["n_seeds"] == 2


def test_pooled_group_bootstrap():
    rng = np.random.default_rng(3)
    y = np.tile([0, 1], 150)
    groups = np.repeat(np.arange(30), 10)
    P = np.stack([np.where(rng.random(300) < acc, y, 1 - y).astype(float) for acc in (0.85, 0.9, 0.95)])
    r = C.pooled_group_bootstrap(y, P, groups, "accuracy", np.random.default_rng(0), 500)
    expected = np.mean([((p > 0.5) == y).mean() for p in P])
    assert r["estimate"] == pytest.approx(expected)
    assert r["ci_lo"] < r["estimate"] < r["ci_hi"]
    # identical seeds: the pooled interval equals the single-model group bootstrap with the same resamples
    one = C.pooled_group_bootstrap(y, P[[0, 0]], groups, "accuracy", np.random.default_rng(5), 500)
    lo, hi = C.boot_ci(y, P[0], groups, "accuracy", np.random.default_rng(5), 500)
    assert (one["ci_lo"], one["ci_hi"]) == pytest.approx((lo, hi))


def test_wilson_known_values():
    lo, hi = C.wilson_ci(8, 10)                          # textbook: 0.490 to 0.943
    assert lo == pytest.approx(0.4902, abs=1e-3) and hi == pytest.approx(0.9433, abs=1e-3)
    assert C.wilson_ci(0, 20)[0] == 0.0 and C.wilson_ci(20, 20)[1] == 1.0
    assert all(np.isnan(C.wilson_ci(0, 0)))


def test_cohen_kappa_matches_sklearn():
    rng = np.random.default_rng(4)
    a = rng.choice(["yes", "no", "unsure"], 120)
    b = np.where(rng.random(120) < 0.7, a, rng.choice(["yes", "no", "unsure"], 120))
    assert C.cohen_kappa(a, b) == pytest.approx(cohen_kappa_score(a, b))
    assert C.cohen_kappa(["x", "y"], ["x", "y"]) == pytest.approx(1.0)
