"""Specimen-clustered uncertainty for the explanation measures (Table 7; revision R8).

The 200 test images of src.evaluate_xai come from a limited number of specimen groups (the `session` column of
xai_per_image.csv holds the specimen group under the specimen-level split), so per-image Wilcoxon tests overstate
the evidence. For every predicted class (all / fresh / spoiled) and method this script reports
  * the mean deletion AUC, insertion AUC and meat share with a 95% CI from resampling specimen groups;
  * the paired difference from the reference (deletion and insertion: method minus random order; meat share:
    meat share minus mask area) with a group-bootstrap CI, the per-image Wilcoxon p (as in the submitted paper) and a
    clustered p: Wilcoxon signed-rank test on the per-group mean differences (each specimen group contributes one value).
Optional (--mixed): a linear mixed model  value ~ method * predicted_class + (1 | group)  for each measure (statsmodels).

With --fill blur|noise the deletion and insertion measures are those of that perturbation baseline (columns
<measure>_<fill> written by `src.evaluate_xai --fills`), compared with the random order under the same fill.

Usage:
    python -m src.xai_stats --xai runs_specimen/xai/xai_per_image.csv --out runs_specimen/R1/xai_stats
    python -m src.xai_stats --xai runs_specimen/R1/xai_fills/pruned/xai_per_image.csv --fill blur \
        --out runs_specimen/R1/xai_fills/pruned/stats_blur
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.stats.cluster import group_index  # noqa: E402

MEASURES = {"deletion_auc": "random_deletion_auc", "insertion_auc": "random_insertion_auc", "meat_share": "mask_area"}
CLASSES = {"all": None, "fresh": 0, "spoiled": 1}
METHODS = ("gradcam", "occlusion", "shap")


def group_boot(values, groups, rng, n_boot):
    """Mean of `values` with a percentile CI from resampling groups (all images of a drawn group enter)."""
    values = np.asarray(values, float)
    uniq, idx = group_index(groups)
    sums = np.array([values[i].sum() for i in idx])
    counts = np.array([len(i) for i in idx])
    draws = rng.integers(0, len(uniq), (n_boot, len(uniq)))
    boot = sums[draws].sum(1) / counts[draws].sum(1)
    return float(values.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def clustered_wilcoxon(diff, groups):
    g = pd.Series(np.asarray(diff, float)).groupby(np.asarray(groups)).mean()
    if (g != 0).sum() < 2:
        return np.nan, len(g)
    return float(wilcoxon(g.to_numpy()).pvalue), len(g)


def analyse(x, rng, n_boot):
    level_rows, diff_rows = [], []
    for cname, cval in CLASSES.items():
        sub = x if cval is None else x[x["pred"] == cval]
        ref = sub.drop_duplicates("path")
        base = {"predicted_class": cname, "n_images": len(ref), "n_groups": ref["session"].nunique()}
        row = {**base, "method": "reference"}
        for m, r in MEASURES.items():
            est, lo, hi = group_boot(ref[r], ref["session"], rng, n_boot)
            row.update({f"{m}": est, f"{m}_lo": lo, f"{m}_hi": hi})
        level_rows.append(row)
        for meth in METHODS:
            d = sub[sub["method"] == meth]
            row = {**base, "method": meth}
            for m, r in MEASURES.items():
                est, lo, hi = group_boot(d[m], d["session"], rng, n_boot)
                row.update({f"{m}": est, f"{m}_lo": lo, f"{m}_hi": hi})
                diff = (d[m] - d[r]).to_numpy()
                dest, dlo, dhi = group_boot(diff, d["session"], rng, n_boot)
                p_cl, n_g = clustered_wilcoxon(diff, d["session"])
                diff_rows.append({**base, "method": meth, "measure": m, "reference": r, "diff": dest,
                                  "diff_lo": dlo, "diff_hi": dhi, "p_images_wilcoxon": float(wilcoxon(diff).pvalue),
                                  "p_clustered_wilcoxon": p_cl, "groups_in_test": n_g,
                                  "ci_excludes_0": bool(dlo > 0 or dhi < 0)})
            level_rows.append(row)
    return pd.DataFrame(level_rows), pd.DataFrame(diff_rows)


def select_fill(x, fill):
    """Rename the <measure>_<fill> columns to the canonical names, so that the analysis is unchanged."""
    if fill == "mean":
        return x
    names = ["deletion_auc", "insertion_auc", "random_deletion_auc", "random_insertion_auc"]
    missing = [f"{n}_{fill}" for n in names if f"{n}_{fill}" not in x.columns]
    if missing:
        raise ValueError(f"{missing} not in the file; run src.evaluate_xai with --fills {fill}")
    return x.drop(columns=names).rename(columns={f"{n}_{fill}": n for n in names})


def mixed_models(x):
    import statsmodels.formula.api as smf
    out = {}
    d = x.assign(cls=np.where(x["pred"] == 1, "spoiled", "fresh"))
    for m, r in MEASURES.items():
        ref = d.drop_duplicates("path").assign(method="reference", value=lambda t: t[r])
        long = pd.concat([d.assign(value=d[m]), ref])[["value", "method", "cls", "session"]]
        fit = smf.mixedlm("value ~ C(method, Treatment('reference')) * cls", long, groups=long["session"]).fit(reml=True)
        out[m] = {"params": fit.params.round(4).to_dict(), "p": fit.pvalues.round(5).to_dict(),
                  "group_var": float(fit.cov_re.iloc[0, 0]), "resid_var": float(fit.scale)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xai", default="runs_specimen/xai/xai_per_image.csv")
    ap.add_argument("--out", default="runs_specimen/R1/xai_stats")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--mixed", action="store_true")
    ap.add_argument("--rng-seed", type=int, default=0)
    ap.add_argument("--fill", default="mean", choices=["mean", "blur", "noise"])
    args = ap.parse_args(argv)
    x = select_fill(pd.read_csv(args.xai), args.fill)
    rng = np.random.default_rng(args.rng_seed)
    levels, diffs = analyse(x, rng, args.n_boot)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    levels.to_csv(out / "table7_ci.csv", index=False)
    diffs.to_csv(out / "table7_differences.csv", index=False)
    summary = {"n_images": int(x["path"].nunique()), "n_groups": int(x["session"].nunique()), "n_boot": args.n_boot,
               "fill": args.fill}
    if args.mixed:
        summary["mixed_models"] = mixed_models(x)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    pd.set_option("display.width", 250)
    print(levels.round(3).to_string(index=False))
    print(diffs.drop(columns=["reference"]).round(4).to_string(index=False))
    print(f"Wrote {out}")
    return levels, diffs


if __name__ == "__main__":
    main()
