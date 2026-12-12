"""src/mask_area_seeds.py on synthetic data with a built-in mask-area cue."""
import numpy as np
import pandas as pd
import pytest

from src import mask_area_seeds as M


def make(tmp_path, seeds=(0, 1, 2)):
    rng = np.random.default_rng(0)
    n = 400
    paths = [f"c/img_{i}.jpg" for i in range(n)]
    y = np.tile([0, 1], n // 2)
    area = np.where(y == 1, rng.uniform(0.1, 1.0, n), rng.uniform(0.8, 1.0, n))
    pd.DataFrame({"path": paths, "mask_area": area}).to_csv(tmp_path / "segmentation.csv", index=False)
    for s in seeds:
        rows = []
        for model, strength in (("meatguard_s:pruned", 1.0), ("teacher:resnet50", 0.0)):
            # cue model: P(spoiled) falls with mask area for spoiled images; no-cue model: always right
            p = np.where(y == 1, 1.0 - strength * area + 0.05 * rng.standard_normal(n) + (1 - strength) * 0.5, 0.1)
            rows.append(pd.DataFrame({"model": model, "path": paths, "session": np.arange(n) // 10, "label": y,
                                      "p_spoiled": np.clip(p, 0, 1)}))
        d = tmp_path / f"seed_{s}" / "results"
        d.mkdir(parents=True)
        pd.concat(rows).to_csv(d / "predictions.csv", index=False)
    return tmp_path


def test_cue_detected_only_for_cue_model(tmp_path):
    runs = make(tmp_path)
    summary = M.main(["--runs", str(runs), "--segmentation", str(runs / "segmentation.csv"), "--no-figure"])
    out = runs / "R1" / "mask_area"
    rho = pd.read_csv(out / "spearman_summary.csv").set_index("model")
    assert rho.loc["meatguard_s:pruned", "rho_mean"] < -0.8
    assert rho.loc["meatguard_s:pruned", "seeds_q4_lowest_recall"] == 3
    rec = pd.read_csv(out / "recall_by_quartile_summary.csv")
    t = rec[rec["model"] == "teacher:resnet50"]
    assert (t["mean"] == 1.0).all() and (t["n_seeds"] == 3).all()
    assert summary["auc_one_minus_mask_area"] > 0.6
    assert len(summary["quartile_edges"]) == 5


def test_missing_area_fails(tmp_path):
    runs = make(tmp_path)
    seg = pd.read_csv(runs / "segmentation.csv").iloc[:-5]
    seg.to_csv(runs / "segmentation.csv", index=False)
    with pytest.raises(ValueError, match="missing"):
        M.main(["--runs", str(runs), "--segmentation", str(runs / "segmentation.csv"), "--no-figure"])


def test_figure(tmp_path):
    runs = make(tmp_path)
    s = M.main(["--runs", str(runs), "--segmentation", str(runs / "segmentation.csv")])
    assert (runs / "R1" / "mask_area" / "mask_area_seeds.tiff").exists() and s["figure"]
