"""Impact of the residual weak train-test matches on the reported test performance (revision R1, comment 3).

Under the specimen-level split, no test image has a training image of the same piece of meat with >= 20 inliers, but a
few keep a weak match (15-19 inliers). This script finds them from the verified candidate pairs (edges.csv of
specimen_groups), recomputes the test metrics of every model and seed without them, and compares the accuracy on the
flagged images with the rest. If the weak matches leaked information, removing them would lower the scores and the
flagged images would be easier than the others.

Settings: all test images; without the test images with a match of >= 15 (and, more strictly, >= 10) inliers; without
every test specimen group that contains such an image (which also covers matches the candidate search did not list).

Usage:
    python -m src.residual_impact --check runs/specimen_check --runs runs_specimen --out runs_specimen/R1/residual_matches
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score


def flagged_images(specimens, edges, min_inliers):
    """Test images with a verified match of >= min_inliers to a training image: Series path -> max inliers."""
    split = specimens.set_index("path")["split"]
    e = edges.assign(sa=edges["a"].map(split), sb=edges["b"].map(split))
    cross = e[((e["sa"] == "test") & (e["sb"] == "train")) | ((e["sa"] == "train") & (e["sb"] == "test"))]
    cross = cross.assign(test=cross["a"].where(cross["sa"] == "test", cross["b"]))
    return cross[cross["inliers"] >= min_inliers].groupby("test")["inliers"].max()


def combine(flagged, residual_list, min_inliers):
    """Union of the edges.csv matches and the test images of a residual_list.csv at >= min_inliers (max inliers)."""
    r = residual_list[(residual_list["split"] == "test") & (residual_list["inliers"] >= min_inliers)]
    both = pd.concat([flagged, r.set_index("path")["inliers"]])
    return both.groupby(level=0).max().rename_axis("test")


def metrics(df):
    y, yhat = df["label"].to_numpy(), (df["p_spoiled"].to_numpy() > 0.5).astype(int)
    return {"n": len(df), "accuracy": accuracy_score(y, yhat), "macro_f1": f1_score(y, yhat, average="macro"),
            "spoiled_recall": recall_score(y, yhat, pos_label=1, zero_division=0)}


def evaluate(preds, settings):
    """preds: columns seed, model, path, session, label, p_spoiled. settings: {name: set of excluded paths}."""
    rows = []
    for (seed, model), d in preds.groupby(["seed", "model"]):
        for name, drop in settings.items():
            rows.append({"seed": seed, "model": model, "setting": name, **metrics(d[~d["path"].isin(drop)])})
    per_seed = pd.DataFrame(rows)
    base = per_seed[per_seed["setting"] == "all"].set_index(["seed", "model"])["macro_f1"]
    per_seed["delta_macro_f1"] = per_seed["macro_f1"] - per_seed.set_index(["seed", "model"]).index.map(base)
    summary = (per_seed.groupby(["model", "setting"], sort=False)
               .agg(n=("n", "first"), macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
                    delta_mean=("delta_macro_f1", "mean"), delta_min=("delta_macro_f1", "min"),
                    delta_max=("delta_macro_f1", "max"), seeds=("seed", "nunique")).reset_index())
    return per_seed, summary


def flagged_accuracy(preds, flagged):
    """Accuracy on the flagged images and on the other test images, pooled over seeds, per model."""
    p = preds.assign(correct=((preds["p_spoiled"] > 0.5).astype(int) == preds["label"]),
                     flagged=preds["path"].isin(flagged))
    return (p.groupby(["model", "flagged"])["correct"].agg(["mean", "size"]).unstack("flagged")
            .set_axis(["acc_other", "acc_flagged", "n_other", "n_flagged"], axis=1).reset_index())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", default="runs/specimen_check", help="specimens.csv and edges.csv")
    ap.add_argument("--runs", default="runs_specimen", help="seed_<s>/results/predictions.csv inside")
    ap.add_argument("--residual-list", default=None,
                    help="residual_list.csv of src.residual_list (top-k search); its matches are added to edges.csv")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    check, runs = Path(args.check), Path(args.runs)
    out = Path(args.out) if args.out else runs / "R1" / "residual_matches"
    out.mkdir(parents=True, exist_ok=True)

    spec, edges = pd.read_csv(check / "specimens.csv"), pd.read_csv(check / "edges.csv")
    f15, f10 = flagged_images(spec, edges, 15), flagged_images(spec, edges, 10)
    n_edges15 = len(f15)
    if args.residual_list:
        f15, f10 = (combine(f, pd.read_csv(args.residual_list), t) for f, t in ((f15, 15), (f10, 10)))
    group = spec.set_index("path")["session"]
    groups15 = set(group.reindex(f15.index))
    test = spec[spec["split"] == "test"]
    in_groups = set(test.loc[test["session"].isin(groups15), "path"])

    preds = pd.concat([pd.read_csv(f).assign(seed=int(f.parent.parent.name.split("_")[1]))
                       for f in sorted(runs.glob("seed_*/results/predictions.csv"))], ignore_index=True)
    settings = {"all": set(), "without >=15-inlier images": set(f15.index),
                "without >=10-inlier images": set(f10.index), "without their specimen groups": in_groups}
    per_seed, summary = evaluate(preds, settings)
    acc = flagged_accuracy(preds, set(f15.index))

    f15.rename("max_inliers").to_csv(out / "flagged_images.csv")
    per_seed.to_csv(out / "residual_per_seed.csv", index=False)
    summary.to_csv(out / "residual_summary.csv", index=False)
    acc.to_csv(out / "flagged_accuracy.csv", index=False)
    info = {"n_test": int(len(test)), "flagged_ge15": int(len(f15)), "flagged_ge10": int(len(f10)),
            "flagged_classes": spec.set_index("path").loc[f15.index, "class"].value_counts().to_dict(),
            "groups_with_flagged": int(len(groups15)), "images_in_those_groups": int(len(in_groups)),
            "n_test_groups": int(test["session"].nunique()), "seeds": sorted(preds["seed"].unique().tolist()),
            "max_abs_delta_macro_f1": float(per_seed["delta_macro_f1"].abs().max()),
            "flagged_ge15_from_edges": int(n_edges15),
            "source": ("verified candidate pairs (edges.csv) and the top-k residual search (" + args.residual_list + ")"
                       if args.residual_list else
                       "verified candidate pairs (edges.csv); the final residual check of specimen_groups (top-3 "
                       "search) reported 20 test images at >= 15 inliers, the group setting covers matches not listed")}
    (out / "summary.json").write_text(json.dumps(info, indent=2))
    pd.set_option("display.width", 250)
    print(json.dumps(info, indent=2))
    print(summary.round(4).to_string(index=False))
    print(acc.round(3).to_string(index=False))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
