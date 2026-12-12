"""Aggregate the multi-seed runs (revision R1, reviewer comment 5) into Tables 5 and 6 and the seed-spread figure.

Reads, for every seed, <runs>/seed_<s>/results/predictions.csv and test_results.json (written by src/evaluate.py
through `src/main.py --all-seeds`). All seeds must have been evaluated on the same test images, labels and specimen
groups (the `session` column of predictions.csv holds the specimen group under the specimen-level split).

Two sources of uncertainty are reported separately:
  * training variation: mean, SD and t-interval of each metric over the seeds;
  * test-specimen sampling: a group bootstrap of the seed-averaged metric (src.stats.cluster.pooled_group_bootstrap).
variance_decomposition.csv compares the two directly (seed SD against the group-bootstrap SD of one model).

Paired comparisons (Table 6) are run per seed against the distilled MeatGuard-S, then summarised over seeds
(sign consistency, number of seeds with clustered p < 0.05) and pooled: the per-group discordance differences are
averaged over seeds before the cluster-adjusted McNemar test and the group bootstrap of the accuracy difference.

Usage:
    python -m src.aggregate_seeds --runs runs_specimen
    python -m src.aggregate_seeds --runs runs_specimen --seeds 42 0 1 --out runs_specimen/R1/seeds_partial

Writes to --out (default <runs>/R1/seeds/): per_seed_metrics.csv, table5_seeds.csv, table6_seeds_per_seed.csv,
table6_seeds.csv, variance_decomposition.csv, summary.json and seed_spread_<metric>.{pdf,tiff,png}.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.stats.cluster import (durkalski, durkalski_from_diffs, group_index, metrics, paired_comparison,  # noqa: E402
                               pooled_group_bootstrap, roc_auc, seed_summary)

METRICS = ["accuracy", "macro_f1", "spoiled_recall", "fresh_recall", "roc_auc"]
COST = ["params_m", "gmacs", "file_size_mb", "cpu_latency_ms"]
REFERENCE = "meatguard_s:distilled"
EXTRA_PAIRS = [("meatguard_s:pruned", "meatguard_s:int8"), ("meatguard_s:pruned", "meatguard_s:deployed")]


# --------------------------------------------------------------------------------------------- loading

def discover_seeds(runs):
    seeds = []
    for d in Path(runs).glob("seed_*"):
        m = re.fullmatch(r"seed_(-?\d+)", d.name)
        if m and (d / "results" / "predictions.csv").exists():
            seeds.append(int(m.group(1)))
    return sorted(seeds)


def load_seed(runs, seed):
    res = Path(runs) / f"seed_{seed}" / "results"
    pred = pd.read_csv(res / "predictions.csv")
    info = json.loads((res / "test_results.json").read_text()) if (res / "test_results.json").exists() else {}
    return pred, info


def base_table(preds, infos):
    """The test images common to all seeds (path, label, group), after checking that every seed agrees."""
    base = None
    for seed, pred in preds.items():
        t = pred.drop_duplicates("path").set_index("path")[["label", "session"]].sort_index()
        if t.index.duplicated().any():
            raise ValueError(f"seed {seed}: duplicated test paths")
        if base is None:
            base, first = t, seed
            continue
        if not t.index.equals(base.index):
            raise ValueError(f"seed {seed}: test images differ from seed {first} "
                             f"({len(t.index.symmetric_difference(base.index))} paths)")
        for col in ("label", "session"):
            if not (t[col].astype(str) == base[col].astype(str)).all():
                raise ValueError(f"seed {seed}: test {col}s differ from seed {first}")
    shas = {s: i.get("split_sha256") for s, i in infos.items() if i.get("split_sha256")}
    if len(set(shas.values())) > 1:
        raise ValueError(f"split files differ between seeds: {shas}")
    return base.rename(columns={"session": "group"})


def probabilities(pred, paths):
    """{model: p_spoiled aligned to paths}; checks that every model covers every test image once."""
    out = {}
    for model, g in pred.groupby("model"):
        s = g.set_index("path")["p_spoiled"]
        if s.index.duplicated().any() or not s.index.sort_values().equals(paths):
            raise ValueError(f"model {model}: predictions do not cover the test images exactly once")
        out[model] = s.loc[paths].to_numpy(dtype=float)
    return out


def model_order(models):
    from src.viz.style import MODEL_ORDER
    known = [m for m in MODEL_ORDER if m in models]
    return known + sorted(m for m in models if m not in known)


# --------------------------------------------------------------------------------------------- tables

def per_seed_table(y, probs, infos):
    rows = []
    for seed, by_model in probs.items():
        for model, p in by_model.items():
            m = metrics(y, p)
            cost = infos.get(seed, {}).get("models", {}).get(model, {})
            rows.append({"seed": seed, "model": model, **{k: m[k] for k in METRICS if k != "roc_auc"},
                         "roc_auc": roc_auc(y, p), "errors": m["errors"],
                         **{c: cost.get(c) for c in COST}})
    return pd.DataFrame(rows)


def stack(probs, model):
    seeds = [s for s in probs if model in probs[s]]
    return seeds, np.stack([probs[s][model] for s in seeds])


def table5(y, groups, probs, per_seed, models, rng, n_boot):
    rows = []
    for model in models:
        seeds, P = stack(probs, model)
        row = {"model": model, "n_seeds": len(seeds), "seeds": " ".join(map(str, seeds))}
        ps = per_seed[per_seed["model"] == model]
        for k in METRICS:
            s = seed_summary(ps[k].to_numpy(dtype=float))
            g = pooled_group_bootstrap(y, P, groups, k, rng, n_boot)
            row.update({f"{k}_mean": s["mean"], f"{k}_sd": s["sd"], f"{k}_seed_ci_lo": s["ci_lo"],
                        f"{k}_seed_ci_hi": s["ci_hi"], f"{k}_min": s["min"], f"{k}_max": s["max"],
                        f"{k}_group_ci_lo": g["ci_lo"], f"{k}_group_ci_hi": g["ci_hi"]})
        for c in COST:
            v = pd.to_numeric(ps[c], errors="coerce").dropna()
            row[c] = float(v.median()) if len(v) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def variance_decomposition(y, groups, probs, per_seed, models, rng, n_boot, keys=("macro_f1", "accuracy")):
    """Seed SD of each metric against the specimen-sampling SD of one model (group bootstrap, averaged over seeds)."""
    rows = []
    for model in models:
        seeds, P = stack(probs, model)
        for k in keys:
            seed_sd = seed_summary(per_seed.loc[per_seed["model"] == model, k].to_numpy(dtype=float))["sd"]
            group_sd = float(np.mean([pooled_group_bootstrap(y, P[[i]], groups, k, rng, n_boot)["boot_sd"]
                                      for i in range(len(seeds))]))
            rows.append({"model": model, "metric": k, "n_seeds": len(seeds), "seed_sd": seed_sd,
                         "group_bootstrap_sd": group_sd,
                         "group_to_seed_sd_ratio": group_sd / seed_sd if seed_sd and seed_sd > 0 else np.nan})
    return pd.DataFrame(rows)


def comparison_pairs(models, reference=REFERENCE):
    pairs = [(reference, m) for m in models if m != reference] if reference in models else []
    extra = [(a, b) for a, b in EXTRA_PAIRS if a in models and b in models]
    return pairs + [pr for pr in extra if pr not in pairs]          # no pair twice (e.g. --reference pruned)


def table6(y, groups, probs, models, rng, n_boot, reference=REFERENCE):
    per_seed_rows, pooled_rows = [], []
    for a, b in comparison_pairs(models, reference):
        seeds = [s for s in probs if a in probs[s] and b in probs[s]]
        d_ks = []
        for s in seeds:
            r = paired_comparison(y, probs[s][a], probs[s][b], groups, rng, n_boot=n_boot)
            per_seed_rows.append({"seed": s, "reference": a, "compared": b, **r})
            ok_a, ok_b = (probs[s][a] > 0.5) == y, (probs[s][b] > 0.5) == y
            _, _, d_k, n_k = durkalski(ok_a, ok_b, groups)
            d_ks.append(d_k)
        rs = pd.DataFrame([r for r in per_seed_rows if r["reference"] == a and r["compared"] == b])
        dbar = np.mean(d_ks, axis=0)                                 # per-group difference averaged over seeds
        x2, p = durkalski_from_diffs(dbar)
        boots = np.empty(n_boot)
        for i in range(n_boot):
            pick = rng.integers(0, len(dbar), len(dbar))
            boots[i] = dbar[pick].sum() / n_k[pick].sum()
        d = rs["acc_diff"].to_numpy()
        pooled_rows.append({
            "reference": a, "compared": b, "n_seeds": len(seeds),
            "acc_diff_mean": float(d.mean()), "acc_diff_sd": float(d.std(ddof=1)) if len(d) > 1 else np.nan,
            "acc_diff_min": float(d.min()), "acc_diff_max": float(d.max()),
            "seeds_compared_better": int((d > 0).sum()), "seeds_reference_better": int((d < 0).sum()),
            "seeds_p_clustered_lt_0.05": int((rs["p_mcnemar_clustered"] < 0.05).sum()),
            "median_p_clustered": float(rs["p_mcnemar_clustered"].median()),
            "median_p_images": float(rs["p_mcnemar_images"].median()),
            "pooled_acc_diff_ci_lo": float(np.percentile(boots, 2.5)),
            "pooled_acc_diff_ci_hi": float(np.percentile(boots, 97.5)),
            "pooled_x2_durkalski": x2, "pooled_p_clustered": p})
    return pd.DataFrame(per_seed_rows), pd.DataFrame(pooled_rows)


# --------------------------------------------------------------------------------------------- figure

def seed_spread_figure(t5, per_seed, metric, path):
    """One row per model: grey dots = single seeds; point = seed mean; thick bar = 95% t-CI over seeds;
    thin bar = 95% group-bootstrap CI over test specimen groups (state this in the caption)."""
    import matplotlib
    matplotlib.use("Agg")
    from src.viz import style
    style.use()
    models = list(t5["model"])
    fig, ax = style.figure("single", height_mm=14 + 7 * len(models))
    for i, model in enumerate(models):
        r = t5.set_index("model").loc[model]
        y = len(models) - 1 - i
        vals = per_seed.loc[per_seed["model"] == model, metric].to_numpy(dtype=float)
        ax.plot(vals, np.full(len(vals), y + 0.28), "o", ms=2.2, color=style.OKABE_ITO["grey"], alpha=0.8,
                zorder=2)                                    # single seeds, just above the intervals
        seed_ci = (r[f"{metric}_seed_ci_lo"], r[f"{metric}_seed_ci_hi"]) if r["n_seeds"] > 1 else None
        style.dual_ci(ax, y, r[f"{metric}_mean"], seed_ci=seed_ci,
                      group_ci=(r[f"{metric}_group_ci_lo"], r[f"{metric}_group_ci_hi"]),
                      color=style.color(model), marker=style.marker(model))
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([style.label(m) for m in reversed(models)])
    ax.set_xlabel({"macro_f1": "Test macro-F1", "accuracy": "Test accuracy", "spoiled_recall": "Spoiled-class recall",
                   "fresh_recall": "Fresh-class recall", "roc_auc": "ROC AUC"}.get(metric, metric))
    ax.grid(axis="y", visible=False)
    return style.save(fig, path)


# --------------------------------------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs_specimen", help="folder containing seed_<s>/")
    ap.add_argument("--seeds", type=int, nargs="*", help="default: every seed_<s>/ with predictions.csv")
    ap.add_argument("--out", default=None, help="default: <runs>/R1/seeds")
    ap.add_argument("--reference", default=REFERENCE, help="reference model of the paired comparisons (Table 6)")
    ap.add_argument("--n-boot", type=int, default=2000, help="group-bootstrap resamples for the metric CIs")
    ap.add_argument("--paired-boot", type=int, default=10000, help="resamples for the accuracy-difference CIs")
    ap.add_argument("--variance-boot", type=int, default=1000, help="resamples for the variance decomposition")
    ap.add_argument("--figure-metric", default="macro_f1", choices=METRICS)
    ap.add_argument("--no-figure", action="store_true")
    ap.add_argument("--rng-seed", type=int, default=0)
    args = ap.parse_args(argv)

    runs = Path(args.runs)
    out = Path(args.out) if args.out else runs / "R1" / "seeds"
    seeds = args.seeds if args.seeds else discover_seeds(runs)
    if not seeds:
        sys.exit(f"No evaluated seeds under {runs} (expected seed_<s>/results/predictions.csv)")
    loaded = {s: load_seed(runs, s) for s in seeds}
    preds, infos = {s: v[0] for s, v in loaded.items()}, {s: v[1] for s, v in loaded.items()}
    base = base_table(preds, infos)
    y, groups, paths = base["label"].to_numpy(int), base["group"].to_numpy(), base.index
    probs = {s: probabilities(preds[s], paths) for s in seeds}
    models = model_order({m for p in probs.values() for m in p})
    rng = np.random.default_rng(args.rng_seed)

    per_seed = per_seed_table(y, probs, infos)
    t5 = table5(y, groups, probs, per_seed, models, rng, args.n_boot)
    var = variance_decomposition(y, groups, probs, per_seed, models, rng, args.variance_boot)
    t6_seed, t6 = table6(y, groups, probs, models, rng, args.paired_boot, args.reference)

    out.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(out / "per_seed_metrics.csv", index=False)
    t5.to_csv(out / "table5_seeds.csv", index=False)
    var.to_csv(out / "variance_decomposition.csv", index=False)
    t6_seed.to_csv(out / "table6_seeds_per_seed.csv", index=False)
    t6.to_csv(out / "table6_seeds.csv", index=False)
    figure = [] if args.no_figure else [str(p) for p in seed_spread_figure(
        t5, per_seed, args.figure_metric, out / f"seed_spread_{args.figure_metric}")]

    missing = {m: [s for s in seeds if m not in probs[s]] for m in models}
    warnings = [f"{m}: missing in seeds {v}" for m, v in missing.items() if v]
    warnings += [f"{m}: only {n} seed(s), no seed SD" for m, n in zip(t5["model"], t5["n_seeds"]) if n < 2]
    summary = {"seeds": seeds, "models": models, "n_test_images": int(len(y)),
               "n_test_groups": int(len(group_index(groups)[0])),
               "split_sha256": sorted({i.get("split_sha256") for i in infos.values() if i.get("split_sha256")}),
               "reference": args.reference, "n_boot": args.n_boot, "paired_boot": args.paired_boot,
               "variance_boot": args.variance_boot, "rng_seed": args.rng_seed, "warnings": warnings,
               "figure": [Path(f).name for f in figure]}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
    cols = ["model", "n_seeds", "macro_f1_mean", "macro_f1_sd", "macro_f1_group_ci_lo", "macro_f1_group_ci_hi",
            "spoiled_recall_mean", "roc_auc_mean"]
    print(f"Seeds {seeds}: {len(y)} test images, {summary['n_test_groups']} specimen groups")
    print(t5[cols].round(3).to_string(index=False))
    if len(t6):
        print(t6[["reference", "compared", "n_seeds", "acc_diff_mean", "seeds_compared_better",
                  "seeds_p_clustered_lt_0.05", "pooled_p_clustered"]].round(4).to_string(index=False))
    for w in warnings:
        print("warning:", w)
    print(f"Wrote {out}")
    return summary


if __name__ == "__main__":
    main()
