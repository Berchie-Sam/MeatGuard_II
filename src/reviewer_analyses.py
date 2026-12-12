"""Analyses added in response to the simulated pre-submission review (2026-11-15).

1. Cluster-aware paired comparisons on the specimen-level split. Images of one specimen group are not independent, so
   the exact McNemar test on images (Table 6) overstates significance. Reported here for each pair of models:
   - the accuracy difference with a 95% bootstrap CI from resampling test specimen groups;
   - a two-sided bootstrap p-value (share of resamples on the other side of zero, doubled);
   - the cluster-adjusted McNemar test of Durkalski et al. (2003), Stat Med 22(15):2417-2428,
     X2 = (sum_k (b_k - c_k))^2 / sum_k (b_k - c_k)^2, 1 df, with b_k, c_k the discordant counts in group k.
2. Leakage subset analysis on the capture-session split. Test images are divided into those with a same-class training
   image of the same piece of meat (>= 30 inliers among the three most similar training images, as in Section 3.2.3)
   and those without; every model trained on the session split is evaluated on both subsets.

Usage (paths default to the paper folder layout):
    python -m src.reviewer_analyses --paper-dir "D:/Research_Work/paperpwork/AI/MeatGuard_II-paper"
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.stats.cluster import boot_ci, metrics, paired_comparison

N_BOOT = 10000
SEED = 0


def wide(pred):
    w = pred.pivot(index="path", columns="model", values="p_spoiled")
    meta = pred.drop_duplicates("path").set_index("path").loc[w.index, ["session", "label"]]
    return w, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper-dir", default="D:/Research_Work/paperpwork/AI/MeatGuard_II-paper")
    ap.add_argument("--match-inliers", type=int, default=30)
    args = ap.parse_args()
    root = Path(args.paper_dir)
    out = root / "runs_specimen" / "reviewer_analyses"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    # 1. Cluster-aware paired comparisons, specimen-level split
    w, meta = wide(pd.read_csv(root / "runs_specimen/results/predictions.csv"))
    y, g = meta["label"].to_numpy(), meta["session"].to_numpy()
    pairs = [("meatguard_s:distilled", m) for m in ["teacher:resnet50", "baseline:efficientnet_b0",
             "baseline:mobilenet_v3_small", "baseline:shufflenet_v2_x1_0", "meatguard_s:scratch", "meatguard_s:pruned"]]
    pairs += [("meatguard_s:pruned", "meatguard_s:int8"), ("meatguard_s:pruned", "meatguard_s:deployed"),
              ("meatguard_s:pruned", "baseline:mobilenet_v3_small"), ("meatguard_s:deployed", "baseline:mobilenet_v3_small"),
              ("baseline:mobilenet_v3_small", "baseline:efficientnet_b0"), ("baseline:mobilenet_v3_small", "teacher:resnet50"),
              ("baseline:mobilenet_v3_small", "baseline:shufflenet_v2_x1_0")]
    rows = [{"reference": a, "compared": b, **paired_comparison(y, w[a].to_numpy(), w[b].to_numpy(), g, rng, n_boot=N_BOOT)}
            for a, b in pairs]
    paired = pd.DataFrame(rows)
    paired.to_csv(out / "paired_tests_clustered.csv", index=False)

    # 2. Leakage subset analysis, capture-session split
    nb = pd.read_csv(root / "runs/specimen_check/neighbours.csv")
    nb = nb[(nb["query_split"] == "test") & (nb["pair"] == "test->train") & (nb["pool"] == "same_class") & (nb["rank"] < 3)]
    best = nb.assign(best=nb[["inliers", "inliers_flipped"]].max(axis=1)).groupby("query")["best"].max()
    ws, ms = wide(pd.read_csv(root / "runs/results/predictions.csv"))
    best = best.reindex(ws.index).fillna(0)
    matched = (best >= args.match_inliers).to_numpy()
    ys, gs = ms["label"].to_numpy(), ms["session"].to_numpy()
    sub_rows = []
    for model in ws.columns:
        for name, mask in [("all", np.ones_like(matched)), ("matched", matched), ("unmatched", ~matched)]:
            p = ws[model].to_numpy()[mask]
            r = {"model": model, "subset": name, "n_sessions": int(len(np.unique(gs[mask]))), **metrics(ys[mask], p)}
            lo, hi = boot_ci(ys[mask], p, gs[mask], "macro_f1", rng)
            r.update({"macro_f1_ci_lo": lo, "macro_f1_ci_hi": hi})
            blo, bhi = boot_ci(ys[mask], p, gs[mask], "balanced_accuracy", rng)
            r.update({"balanced_accuracy_ci_lo": blo, "balanced_accuracy_ci_hi": bhi})
            sub_rows.append(r)
    subsets = pd.DataFrame(sub_rows)
    subsets.to_csv(out / "leakage_subsets_session_split.csv", index=False)

    # Specimen-split reference values for the same models, for direct comparison
    spec = pd.DataFrame([{"model": m, **metrics(y, w[m].to_numpy())} for m in w.columns])
    spec.to_csv(out / "specimen_split_reference.csv", index=False)

    summary = {"n_boot_paired": N_BOOT, "seed": SEED, "match_inliers": args.match_inliers,
               "session_split_test_matched": int(matched.sum()), "session_split_test_unmatched": int((~matched).sum()),
               "matched_by_class": {"fresh": int(matched[ys == 0].sum()), "spoiled": int(matched[ys == 1].sum())},
               "unmatched_by_class": {"fresh": int((~matched)[ys == 0].sum()), "spoiled": int((~matched)[ys == 1].sum())}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(json.dumps(summary, indent=2))
    print(paired.round(4).to_string())
    print(subsets.round(3).to_string())
    print(spec.round(3).to_string())


if __name__ == "__main__":
    main()
