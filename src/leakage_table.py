"""Leakage diagnostics under three splits of MeatScan (revision R4).

Splits
  random    per-image 70/15/15 permutation, as src.data.dataset.random_split_indices (seed 42) over the ImageFolder
            order (classes sorted, files sorted by name);
  session   capture-session split (test/val membership from neighbours.csv of src.data.specimen_check);
  specimen  specimen-level split (specimens.csv).
Diagnostics for the test partition (share of test images)
  same_capture_session_in_train  a training image comes from the same capture session (burst near-duplicates);
  specimen_group_in_train        a training image belongs to the same specimen group;
  direct_match_ge20 / ge30       a geometrically verified training image with >= 20 / 30 inliers. For the session split
                                 this is the top-3 search of specimen_check; for the specimen split, the final residual
                                 check (groups_report.json); for the random split, the union of all verified pairs in
                                 edges.csv and neighbours.csv, which is a lower bound because not every pair was verified.
Optionally joins the test macro-F1 per model and split (--f1 CSV with columns split, model, macro_f1).

Usage:
    python -m src.leakage_table --check runs/specimen_check --out runs_specimen/R1/leakage
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def imagefolder_order(paths):
    """ImageFolder order: class folders sorted, then file names sorted within each class."""
    df = pd.DataFrame({"path": paths})
    df["cls"] = df["path"].str.split("/").str[0]
    df["name"] = df["path"].str.split("/").str[-1]
    return df.sort_values(["cls", "name"])["path"].tolist()


def random_split(paths, seed=42, ratios=(0.70, 0.15, 0.15)):
    order = imagefolder_order(paths)
    n = len(order)
    idx = np.random.RandomState(seed).permutation(n)
    n_train, n_val = int(ratios[0] * n), int(ratios[1] * n)
    split = np.empty(n, dtype=object)
    split[idx[:n_train]], split[idx[n_train:n_train + n_val]], split[idx[n_train + n_val:]] = "train", "val", "test"
    return pd.Series(split, index=order)


def session_split(spec, neighbours):
    q = neighbours.drop_duplicates("query").set_index("query")["query_split"]
    return pd.Series("train", index=spec.index).where(~spec.index.isin(q.index), q.reindex(spec.index))


def verified_pairs(neighbours, edges):
    a = neighbours[["query", "match", "inliers"]].rename(columns={"query": "a", "match": "b"})
    e = edges[["a", "b", "inliers"]]
    both = pd.concat([a, e, a.rename(columns={"a": "b", "b": "a"}), e.rename(columns={"a": "b", "b": "a"})])
    return both.groupby(["a", "b"], as_index=False)["inliers"].max()


def diagnostics(split, spec, pairs):
    test = split[split == "test"].index
    train = set(split[split == "train"].index)
    sess_train = set(spec.loc[list(train), "capture_session"])
    grp_train = set(spec.loc[list(train), "session"])
    t = spec.loc[test]
    p = pairs[pairs["a"].isin(test) & pairs["b"].isin(train)].groupby("a")["inliers"].max().reindex(test).fillna(0)
    return {"n_test": len(test), "n_test_groups": int(t["session"].nunique()),
            "same_capture_session_in_train": float(t["capture_session"].isin(sess_train).mean()),
            "specimen_group_in_train": float(t["session"].isin(grp_train).mean()),
            "direct_match_ge20": float((p >= 20).mean()), "direct_match_ge30": float((p >= 30).mean())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", default="runs/specimen_check")
    ap.add_argument("--out", default="runs_specimen/R1/leakage")
    ap.add_argument("--f1", default=None, help="CSV with split, model, macro_f1 to join")
    args = ap.parse_args(argv)
    check = Path(args.check)
    spec = pd.read_csv(check / "specimens.csv").set_index("path")
    neighbours = pd.read_csv(check / "neighbours.csv")
    edges = pd.read_csv(check / "edges.csv")
    pairs = verified_pairs(neighbours, edges)
    splits = {"random": random_split(spec.index.tolist()), "session": session_split(spec, neighbours),
              "specimen": spec["split"]}
    rows = []
    for name, s in splits.items():
        d = {"split": name, **diagnostics(s, spec, pairs)}
        if name == "session":       # the top-3 search of specimen_check, as reported in the paper
            q = neighbours[(neighbours["pair"] == "test->train") & (neighbours["pool"] == "same_class")]
            m = q.groupby("query")["inliers"].max()
            d.update(direct_match_ge20=float((m >= 20).mean()), direct_match_ge30=float((m >= 30).mean()))
        if name == "specimen":
            rep = json.loads((check / "groups_report.json").read_text())["residual_leakage"]["test|same_class"]
            d.update(direct_match_ge20=rep["inliers>=20"] / rep["n"], direct_match_ge30=rep["inliers>=30"] / rep["n"],
                     direct_match_ge15=rep["inliers>=15"] / rep["n"])
        d["direct_match_note"] = {"random": "lower bound (verified pairs only)", "session": "top-3 search",
                                  "specimen": "final residual check"}[name]
        rows.append(d)
    tab = pd.DataFrame(rows)
    if args.f1:
        f1 = pd.read_csv(args.f1).pivot(index="split", columns="model", values="macro_f1")
        tab = tab.join(f1, on="split")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out / "leakage_table.csv", index=False)
    (out / "leakage_table.json").write_text(tab.to_json(orient="records", indent=2))
    pd.set_option("display.width", 220)
    print(tab.round(4).T.to_string())
    return tab


if __name__ == "__main__":
    main()
