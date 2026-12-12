"""src/aggregate_seeds.py on synthetic seed runs with known accuracies."""
import json

import numpy as np
import pandas as pd
import pytest

from src import aggregate_seeds as A

N_GROUPS, PER_GROUP = 20, 10


def make_runs(tmp_path, seeds=(42, 0, 1), accs=None, drop=None, alter=None):
    """seed_<s>/results with two models; `accs[model][i]` = accuracy in seed i (errors on whole images)."""
    accs = accs or {"meatguard_s:distilled": [0.80, 0.82, 0.84], "baseline:mobilenet_v3_small": [0.90, 0.92, 0.94]}
    n = N_GROUPS * PER_GROUP
    paths = [f"img_{i:03d}.jpg" for i in range(n)]
    y = np.tile([0, 1], n // 2)
    groups = np.repeat(np.arange(N_GROUPS), PER_GROUP)
    rng = np.random.default_rng(7)
    for i, s in enumerate(seeds):
        rows = []
        for model, acc in accs.items():
            if drop and (model, s) in drop:
                continue
            wrong = rng.permutation(n)[: int(round((1 - acc[i]) * n))]
            p = np.where(y == 1, 0.9, 0.1)
            p[wrong] = 1 - p[wrong]
            rows.append(pd.DataFrame({"model": model, "path": paths, "session": groups, "label": y, "p_spoiled": p}))
        d = tmp_path / f"seed_{s}" / "results"
        d.mkdir(parents=True)
        pred = pd.concat(rows)
        if alter and s == alter:
            pred.loc[pred["path"] == paths[0], "label"] = 1 - y[0]
        pred.to_csv(d / "predictions.csv", index=False)
        (d / "test_results.json").write_text(json.dumps(
            {"split_sha256": "abc", "models": {m: {"params_m": 1.0, "gmacs": 0.1} for m in accs}}))
    return tmp_path


def run(runs, *extra):
    return A.main(["--runs", str(runs), "--n-boot", "200", "--paired-boot", "500", "--variance-boot", "100",
                   "--no-figure", *extra])


def test_table5_means_sd_and_intervals(tmp_path):
    run(make_runs(tmp_path))
    t5 = pd.read_csv(tmp_path / "R1" / "seeds" / "table5_seeds.csv").set_index("model")
    r = t5.loc["meatguard_s:distilled"]
    assert r["n_seeds"] == 3
    assert r["accuracy_mean"] == pytest.approx(0.82, abs=1e-9)
    assert r["accuracy_sd"] == pytest.approx(0.02, abs=1e-9)
    assert r["accuracy_seed_ci_lo"] < 0.82 < r["accuracy_seed_ci_hi"]
    assert r["accuracy_group_ci_lo"] < 0.82 < r["accuracy_group_ci_hi"]
    assert list(t5.index) == ["baseline:mobilenet_v3_small", "meatguard_s:distilled"]   # style order


def test_table6_counts_and_pooled_test(tmp_path):
    run(make_runs(tmp_path))
    out = tmp_path / "R1" / "seeds"
    per = pd.read_csv(out / "table6_seeds_per_seed.csv")
    assert len(per) == 3 and set(per["seed"]) == {42, 0, 1}
    t6 = pd.read_csv(out / "table6_seeds.csv").iloc[0]
    assert t6["compared"] == "baseline:mobilenet_v3_small"
    assert t6["acc_diff_mean"] == pytest.approx(0.10, abs=1e-9)
    assert t6["seeds_compared_better"] == 3
    assert t6["pooled_acc_diff_ci_lo"] > 0 and t6["pooled_p_clustered"] < 0.05


def test_single_seed_pooled_equals_per_seed(tmp_path):
    run(make_runs(tmp_path, seeds=(42,), accs={"meatguard_s:distilled": [0.8],
                                               "baseline:mobilenet_v3_small": [0.9]}))
    out = tmp_path / "R1" / "seeds"
    per = pd.read_csv(out / "table6_seeds_per_seed.csv").iloc[0]
    t6 = pd.read_csv(out / "table6_seeds.csv").iloc[0]
    assert t6["pooled_p_clustered"] == pytest.approx(per["p_mcnemar_clustered"])


def test_missing_model_in_one_seed_is_reported(tmp_path):
    summary = run(make_runs(tmp_path, drop={("baseline:mobilenet_v3_small", 1)}))
    t5 = pd.read_csv(tmp_path / "R1" / "seeds" / "table5_seeds.csv").set_index("model")
    assert t5.loc["baseline:mobilenet_v3_small", "n_seeds"] == 2
    assert any("missing in seeds [1]" in w for w in summary["warnings"])


def test_inconsistent_labels_between_seeds_fail(tmp_path):
    with pytest.raises(ValueError, match="labels differ"):
        run(make_runs(tmp_path, alter=1))


def test_seed_selection_and_figure(tmp_path):
    runs = make_runs(tmp_path)
    summary = A.main(["--runs", str(runs), "--seeds", "42", "0", "--n-boot", "100", "--paired-boot", "200",
                      "--variance-boot", "50"])
    assert summary["seeds"] == [42, 0]
    assert (runs / "R1" / "seeds" / "seed_spread_macro_f1.tiff").exists()


def test_comparison_pairs_unique():
    models = ["meatguard_s:distilled", "meatguard_s:pruned", "meatguard_s:int8", "baseline:mobilenet_v3_small"]
    for ref in ("meatguard_s:distilled", "meatguard_s:pruned"):
        pairs = A.comparison_pairs(models, ref)
        assert len(pairs) == len(set(pairs))
    assert ("meatguard_s:pruned", "meatguard_s:int8") in A.comparison_pairs(models, "meatguard_s:distilled")
