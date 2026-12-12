"""The extent-of-meat cue (Section 4.2, Figure 4) across training seeds (revision R1).

For every seed and model: spoiled-class recall within quartiles of mask area over the spoiled test images, and the
Spearman correlation between mask area and the predicted spoiled probability over the spoiled test images. The
quartile edges and the ROC AUC of (1 - mask area) depend only on the test set, so they are the same for every seed.
Summaries over seeds: mean, SD, min and max per model and quartile, the number of seeds in which the recall in the
largest-mask quartile is the lowest of the four, and the per-seed correlations.

Mask area = fraction of the original frame covered by the meat mask (segmentation.csv of src.data.segment_meat).
A prediction is spoiled when p > 0.5 (src.stats.cluster convention; the published Figure 4 used p >= 0.5, which
differs only for probabilities of exactly 0.5).

Usage:
    python -m src.mask_area_seeds --runs runs_specimen --segmentation data/processed/full/segmentation.csv
Writes to --out (default <runs>/R1/mask_area/): recall_by_quartile_per_seed.csv, recall_by_quartile_summary.csv,
spearman_per_seed.csv, spearman_summary.csv, summary.json and mask_area_seeds.{pdf,tiff,png}.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.aggregate_seeds import discover_seeds, model_order  # noqa: E402
from src.stats.cluster import roc_auc, seed_summary  # noqa: E402


def load(runs, seeds, segmentation):
    area = pd.read_csv(segmentation).set_index("path")["mask_area"]
    frames = []
    for s in seeds:
        p = pd.read_csv(Path(runs) / f"seed_{s}" / "results" / "predictions.csv")
        p["seed"] = s
        frames.append(p)
    pred = pd.concat(frames, ignore_index=True)
    pred["mask_area"] = pred["path"].map(area)
    missing = pred.loc[pred["mask_area"].isna(), "path"].unique()
    if len(missing):
        raise ValueError(f"{len(missing)} test images missing from {segmentation}, e.g. {missing[:3].tolist()}")
    return pred


def quartile_edges(pred):
    ref = pred.drop_duplicates("path")
    return np.quantile(ref.loc[ref["label"] == 1, "mask_area"], [0, 0.25, 0.5, 0.75, 1])


def per_seed_tables(pred, edges):
    quart = lambda a: np.clip(np.searchsorted(edges, a, side="right") - 1, 0, 3)
    rec_rows, rho_rows = [], []
    for (seed, model), d in pred[pred["label"] == 1].groupby(["seed", "model"]):
        q = quart(d["mask_area"].to_numpy())
        hit = (d["p_spoiled"].to_numpy() > 0.5)
        for k in range(4):
            m = q == k
            rec_rows.append({"seed": seed, "model": model, "quartile": k + 1, "n": int(m.sum()),
                             "recall": float(hit[m].mean()) if m.any() else np.nan})
        rho = spearmanr(d["mask_area"], d["p_spoiled"])[0]
        rho_rows.append({"seed": seed, "model": model, "spearman_area_vs_p_spoiled": float(rho),
                         "spoiled_recall": float(hit.mean())})
    return pd.DataFrame(rec_rows), pd.DataFrame(rho_rows)


def summaries(rec, rho, models):
    rows = []
    for (model, q), d in rec.groupby(["model", "quartile"]):
        s = seed_summary(d["recall"].to_numpy())
        rows.append({"model": model, "quartile": q, "n_images": int(d["n"].iloc[0]), **s})
    rec_sum = pd.DataFrame(rows)
    lowest_q4 = (rec.pivot_table(index=["model", "seed"], columns="quartile", values="recall")
                 .apply(lambda r: r[4] <= r[[1, 2, 3]].min(), axis=1).groupby("model").sum())
    rho_rows = []
    for model, d in rho.groupby("model"):
        s = seed_summary(d["spearman_area_vs_p_spoiled"].to_numpy())
        rho_rows.append({"model": model, **{f"rho_{k}": v for k, v in s.items()},
                         "seeds_q4_lowest_recall": int(lowest_q4.get(model, 0)),
                         "seeds_rho_negative": int((d["spearman_area_vs_p_spoiled"] < 0).sum())})
    order = {m: i for i, m in enumerate(models)}
    rec_sum = rec_sum.sort_values(["model", "quartile"], key=lambda c: c.map(order) if c.name == "model" else c)
    rho_sum = pd.DataFrame(rho_rows).sort_values("model", key=lambda c: c.map(order))
    return rec_sum, rho_sum


def figure(rec_sum, rho, models, edges, path):
    import matplotlib
    matplotlib.use("Agg")
    from src.viz import style
    style.use()
    fig, (a, b) = style.figure("double", height_mm=68, ncols=2, gridspec_kw={"width_ratios": [1.25, 1]})
    x = np.arange(1, 5)
    for i, m in enumerate(models):
        d = rec_sum[rec_sum["model"] == m].sort_values("quartile")
        off = (i - (len(models) - 1) / 2) * 0.035                     # small dodge so the bars do not overlap
        a.errorbar(x + off, d["mean"], yerr=[d["mean"] - d["min"], d["max"] - d["mean"]], color=style.color(m),
                   marker=style.marker(m), ms=3.2, lw=1.0, capsize=0, elinewidth=0.6, label=style.label(m))
    a.set_xticks(x, [f"Q{k}\n{edges[k - 1]:.2f}–{edges[k]:.2f}" for k in x])
    a.set_xlabel("Mask area (fraction of frame), quartiles of spoiled test images")
    a.set_ylabel("Spoiled-class recall")              # caption: mean over seeds; bars = min–max
    a.legend(loc="lower left", fontsize=6.5, ncol=1)

    for i, m in enumerate(models):
        v = rho.loc[rho["model"] == m, "spearman_area_vs_p_spoiled"].to_numpy()
        y = len(models) - 1 - i
        b.plot(v, np.full(len(v), y), "o", ms=2.4, color=style.OKABE_ITO["grey"], alpha=0.85)
        b.plot(v.mean(), y, marker=style.marker(m), color=style.color(m), ms=4.5, mec="white", mew=0.5, ls="none")
    b.axvline(0, color="k", lw=0.6)
    b.set_yticks(range(len(models)), [style.label(m) for m in reversed(models)])
    b.set_xlabel("Spearman ρ, mask area vs P(spoiled)")   # caption: spoiled test images; grey = single seeds
    b.grid(axis="y", visible=False)
    style.panel_labels([a, b])
    return style.save(fig, path)


def figure4(rec_sum, ref, models, edges, path):
    """Revised Figure 4 in the published layout: (a) recall by quartile, seed mean with min-max bars (pretrained
    networks grey, floating-point MeatGuard-S variants in colour); (b) mask area of fresh and spoiled test images."""
    import matplotlib
    matplotlib.use("Agg")
    from src.viz import style
    from src.viz.mask_area_figure import CLASS_COLOURS, GRID, INK, PRETRAINED_COLOUR, STUDENTS
    style.use()
    fig, (a, b) = style.figure("double", height_mm=72, ncols=2, gridspec_kw={"width_ratios": [1.15, 1]})   # aspect of the published Figure 4
    x = np.arange(4)
    get = lambda m: rec_sum[rec_sum["model"] == m].sort_values("quartile")
    pretrained = [m for m in models if m.startswith(("teacher:", "baseline:"))]
    for i, m in enumerate(pretrained):
        d = get(m)
        off = (i - (len(pretrained) - 1) / 2) * 0.03
        a.errorbar(x + off, d["mean"], yerr=[d["mean"] - d["min"], d["max"] - d["mean"]], color=PRETRAINED_COLOUR,
                   lw=1.0, elinewidth=0.6, capsize=0, zorder=1)
    a.plot([], [], color=PRETRAINED_COLOUR, lw=1.2,
           label=f"ImageNet-pretrained (teacher, {len(pretrained) - 1} baselines)")
    for j, (m, label, colour, marker) in enumerate(STUDENTS):
        if m in models:
            d = get(m)
            off = 0.06 + j * 0.04
            a.errorbar(x + off, d["mean"], yerr=[d["mean"] - d["min"], d["max"] - d["mean"]], color=colour, lw=1.4,
                       marker=marker, ms=4, mec="white", mew=0.5, elinewidth=0.7, capsize=0, label=label, zorder=3)
    a.set_xticks(x, [f"Q{i + 1}\n{edges[i]:.2f}–{edges[i + 1]:.2f}" for i in range(4)])
    a.set_xlabel("Mask area (fraction of frame), quartiles of spoiled test images", color=INK)
    a.set_ylabel("Spoiled-class recall", color=INK)
    a.legend(frameon=False, loc="lower left")
    for label, (name, colour) in CLASS_COLOURS.items():
        b.hist(ref.loc[ref["label"] == label, "mask_area"], bins=np.linspace(0, 1, 21), density=True,
               histtype="step", lw=1.4, color=colour, label=name)
    b.set_xlabel("Mask area (fraction of frame)", color=INK)
    b.set_ylabel("Density (test images)", color=INK)
    b.legend(frameon=False, loc="upper left")
    for ax in (a, b):
        ax.grid(axis="x", visible=False)
        ax.grid(axis="y", color=GRID, lw=0.6)
    style.panel_labels([a, b])
    return style.save(fig, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs_specimen")
    ap.add_argument("--segmentation", required=True, help="segmentation.csv from src.data.segment_meat")
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--out", default=None, help="default: <runs>/R1/mask_area")
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args(argv)

    runs = Path(args.runs)
    seeds = args.seeds or discover_seeds(runs)
    if not seeds:
        sys.exit(f"No evaluated seeds under {runs}")
    out = Path(args.out) if args.out else runs / "R1" / "mask_area"
    pred = load(runs, seeds, args.segmentation)
    models = model_order(set(pred["model"]))
    edges = quartile_edges(pred)
    ref = pred.drop_duplicates("path")
    rec, rho = per_seed_tables(pred, edges)
    rec_sum, rho_sum = summaries(rec, rho, models)

    out.mkdir(parents=True, exist_ok=True)
    rec.to_csv(out / "recall_by_quartile_per_seed.csv", index=False)
    rec_sum.to_csv(out / "recall_by_quartile_summary.csv", index=False)
    rho.to_csv(out / "spearman_per_seed.csv", index=False)
    rho_sum.to_csv(out / "spearman_summary.csv", index=False)
    fig = [] if args.no_figure else [Path(p).name for p in
                                      [*figure(rec_sum, rho, models, edges, out / "mask_area_seeds"),
                                       *figure4(rec_sum, ref, models, edges, out / "fig4_mask_area_seeds")]]
    summary = {"seeds": seeds, "models": models, "n_test_images": int(len(ref)),
               "n_spoiled_test_images": int((ref["label"] == 1).sum()),
               "quartile_edges": [round(float(e), 4) for e in edges],
               "auc_one_minus_mask_area": roc_auc(ref["label"].to_numpy(), 1 - ref["mask_area"].to_numpy()),
               "figure": fig}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    pd.set_option("display.width", 220)
    print(f"Seeds {seeds}; AUC of 1 - mask area = {summary['auc_one_minus_mask_area']:.3f}; edges {summary['quartile_edges']}")
    wide = rec_sum.pivot(index="model", columns="quartile", values="mean").loc[models]
    lo = rec_sum.pivot(index="model", columns="quartile", values="min").loc[models]
    hi = rec_sum.pivot(index="model", columns="quartile", values="max").loc[models]
    print("Spoiled recall by mask-area quartile: mean [min, max] over seeds")
    print(pd.DataFrame({f"Q{q}": [f"{wide.loc[m, q]:.3f} [{lo.loc[m, q]:.3f}, {hi.loc[m, q]:.3f}]" for m in models]
                        for q in range(1, 5)}, index=models).to_string())
    print(rho_sum[["model", "rho_mean", "rho_sd", "rho_min", "rho_max", "seeds_rho_negative",
                   "seeds_q4_lowest_recall"]].round(3).to_string(index=False))
    print(f"Wrote {out}")
    return summary


if __name__ == "__main__":
    main()
