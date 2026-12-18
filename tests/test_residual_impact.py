import pandas as pd

from src.residual_impact import evaluate, flagged_accuracy, flagged_images


def _data():
    spec = pd.DataFrame({"path": ["t1", "t2", "t3", "r1", "r2"], "split": ["test", "test", "test", "train", "train"],
                         "session": [1, 1, 2, 3, 4], "class": ["a"] * 5})
    edges = pd.DataFrame({"a": ["t1", "r2", "t2", "t1"], "b": ["r1", "t3", "t3", "r2"], "inliers": [17, 12, 40, 3]})
    return spec, edges


def test_flagged_images_only_test_train_pairs_above_threshold():
    spec, edges = _data()
    assert flagged_images(spec, edges, 15).to_dict() == {"t1": 17}            # t2-t3 is test-test, ignored
    assert flagged_images(spec, edges, 10).to_dict() == {"t1": 17, "t3": 12}  # direction of the pair does not matter


def test_evaluate_delta_against_all_images():
    preds = pd.DataFrame({"seed": 0, "model": "m", "path": ["t1", "t2", "t3", "t4"], "session": 1,
                          "label": [1, 0, 1, 0], "p_spoiled": [0.2, 0.1, 0.9, 0.3]})
    per_seed, summary = evaluate(preds, {"all": set(), "drop": {"t1"}})
    row = per_seed.set_index("setting")
    assert row.loc["all", "accuracy"] == 0.75 and row.loc["drop", "accuracy"] == 1.0
    assert row.loc["drop", "delta_macro_f1"] > 0 and row.loc["all", "delta_macro_f1"] == 0
    acc = flagged_accuracy(preds, {"t1"}).iloc[0]
    assert acc["acc_flagged"] == 0 and acc["acc_other"] == 1 and acc["n_flagged"] == 1


def test_combine_adds_residual_list_matches():
    from src.residual_impact import combine
    edges_flags = pd.Series({"a.jpg": 16}, name="inliers").rename_axis("test")
    rl = pd.DataFrame({"split": ["test", "test", "val", "test"], "path": ["a.jpg", "b.jpg", "c.jpg", "d.jpg"],
                       "inliers": [18, 15, 40, 9]})
    out = combine(edges_flags, rl, 15)
    assert out.to_dict() == {"a.jpg": 18, "b.jpg": 15}


def test_best_matches_picks_top_k_same_class():
    import numpy as np
    from src.residual_list import best_matches, counts
    spec = pd.DataFrame({"path": ["t1", "t2", "t3", "q1", "q2"], "class": ["F", "F", "S", "F", "S"],
                         "split": ["train", "train", "train", "test", "test"]})
    emb = np.eye(5, dtype=np.float32)
    emb[3] = [0.9, 0.1, 0, 0, 0]          # q1 closest to t1, then t2
    emb[4] = [0, 0, 1.0, 0, 0]            # q2 only same-class candidate t3
    inl = {("q1", "t1"): 12, ("q1", "t2"): 17, ("q2", "t3"): 25}
    df = best_matches(spec, emb, emb, lambda a, b: inl[(a, b)], k=2)
    got = df.set_index("path")[["best_train", "inliers"]].to_dict("index")
    assert got == {"q1": {"best_train": "t2", "inliers": 17}, "q2": {"best_train": "t3", "inliers": 25}}
    assert counts(df)["test"]["inliers>=15"] == 2


def test_robust_retries_then_scores_minus_one(tmp_path):
    from src.residual_list import robust
    calls = {"n": 0}

    def flaky(a, b):
        calls["n"] += 1
        if calls["n"] < 2:
            raise RuntimeError("read failed")
        return 21
    (tmp_path / "x.jpg").write_bytes(b"")
    (tmp_path / "y.jpg").write_bytes(b"")
    f = robust(flaky, tmp_path, retries=2, wait=0)          # files exist: a transient failure is retried
    assert f("x.jpg", "y.jpg") == 21

    calls["n"] = 0
    g = robust(flaky, tmp_path, retries=2, wait=0)          # a missing file is not retried
    assert g("x.jpg", "absent.jpg") == -1 and g.missing == {"absent.jpg"} and calls["n"] == 1
