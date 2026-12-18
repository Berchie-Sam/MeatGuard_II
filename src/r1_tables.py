"""Tables and figures of the revision (R1) GPU experiments, from the files the runs wrote (no numbers typed by hand).

Subcommands
  random-split  write the random image-level 70/15/15 split (seed 42) as a split CSV that the pipeline can train on
                (reviewer comment 4). The split is the one the leakage diagnostics use (src.leakage_table.random_split).
                Its `session` column is one id per image, so that the split check passes and test CIs resample images;
                the capture session and specimen group are kept as extra columns.
  split-f1      test macro-F1 per model under the random, capture-session and specimen-level splits (comment 4):
                split_f1.csv (input of `src.leakage_table --f1`) and the split figure: (a) leakage diagnostics per
                split, (b) slopegraph of macro-F1 from random to specimen-level split, one line per model.
  ablations     MeatGuard-S architecture ablations and the pretrained hybrids over seeds (comment 6): mean, SD and
                t-interval of each metric, median cost; and the accuracy-against-cost figure with the Pareto front.
  split-sweep   sensitivity of the specimen-level split to the matching thresholds (comment 3): groups, residual
                matches, partition sizes and the test macro-F1 of the retrained models per setting.
  xai-fills     Figure 5(e): deletion and insertion AUC relative to the random order, by perturbation fill and
                predicted class, with specimen-group CIs (from `src.xai_stats --fill`) (comment 8).

Usage: see each subcommand's --help, or notebooks/06_r1_gpu_experiments.ipynb.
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

SPLIT_ORDER = ["random", "session", "specimen"]


def read_json(path):
    return json.loads(Path(path).read_text())


def canonical_model(name):
    """Model key used across splits: the teacher differs per split (selected or fixed), so it becomes 'teacher'."""
    return "teacher" if name.startswith("teacher:") else name


# --------------------------------------------------------------------------------------------- random split
def random_split_table(spec, seed=42):
    from src.leakage_table import random_split
    s = random_split(spec["path"].tolist(), seed=seed)
    out = spec.set_index("path").loc[s.index].rename_axis("path").reset_index()
    return pd.DataFrame({"path": out["path"], "class": out["class"], "session": np.arange(len(out)),
                         "capture_session": out["capture_session"], "specimen_group": out["session"],
                         "split": s.to_numpy()})


def cmd_random_split(args):
    spec = pd.read_csv(args.specimens)
    tab = random_split_table(spec, args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    tab.to_csv(args.out, index=False)
    print(tab["split"].value_counts().to_dict(), "->", args.out)
    return tab


# --------------------------------------------------------------------------------------------- split F1
def split_f1_table(results):
    """results: {split: test_results.json path}. One row per split and model."""
    rows = []
    for split, path in results.items():
        if not Path(path).exists():
            print(f"[split-f1] {split}: {path} not found, skipped")
            continue
        for name, m in read_json(path)["models"].items():
            ci = m.get("macro_f1_ci95_sessions") or [np.nan, np.nan]
            rows.append({"split": split, "model": canonical_model(name), "model_name": name,
                         "macro_f1": m["macro_f1"], "macro_f1_lo": ci[0], "macro_f1_hi": ci[1],
                         "accuracy": m["accuracy"], "spoiled_recall": m["recall_positive"]})
    return pd.DataFrame(rows)


def split_figure(f1, leakage, path):
    import matplotlib
    matplotlib.use("Agg")
    from src.viz import style
    style.use()
    fig, (a, b) = style.figure("double", height_mm=66, ncols=2, gridspec_kw={"width_ratios": [1, 1.25]})
    diag = [("same_capture_session_in_train", "Same\ncapture\nsession"),
            ("specimen_group_in_train", "Same\nspecimen\ngroup"),
            ("direct_match_ge20", "Verified\nmatch\n(≥ 20 inl.)")]
    splits = [s for s in SPLIT_ORDER if s in set(leakage["split"])] if leakage is not None else []
    if splits:
        width = 0.8 / len(splits)
        shades = {"random": style.OKABE_ITO["grey"], "session": style.OKABE_ITO["sky"], "specimen": style.OKABE_ITO["blue"]}
        for k, s in enumerate(splits):
            r = leakage.set_index("split").loc[s]
            xs = np.arange(len(diag)) + (k - (len(splits) - 1) / 2) * width
            vals = [100 * r[c] for c, _ in diag]
            a.bar(xs, vals, width, color=shades[s], label=style.SPLITS[s])
            for xv, v in zip(xs, vals):
                if v < 0.5:                                  # a zero bar is invisible: say so
                    a.text(xv, 1, "0", ha="center", va="bottom", fontsize=6)
        a.set_xticks(range(len(diag)))
        a.set_xticklabels([l for _, l in diag], fontsize=6.5)
        a.set_ylabel("Test images linked to training (%)")
        a.set_ylim(0, 125)
        a.set_yticks(range(0, 101, 20))
        a.legend(loc="upper center", ncol=len(splits), fontsize=6, columnspacing=0.8, handlelength=1.2)
    splits_f1 = [s for s in SPLIT_ORDER if s in set(f1["split"])]
    x = {s: i for i, s in enumerate(splits_f1)}
    # only the models trained on every split (on the random split: teacher, the baselines, MeatGuard-S without KD)
    n_splits = f1.groupby("model")["split"].nunique()
    models = [m for m in n_splits.index if n_splits[m] == len(splits_f1)]
    order = ["teacher"] + [m for m in style.MODEL_ORDER if m in models]
    models = [m for m in order if m in models] + sorted(set(models) - set(order))
    teacher_style = ("Teacher", style.OKABE_ITO["black"], "o")
    for k, model in enumerate(models):
        g = f1[f1["model"] == model].set_index("split").loc[splits_f1]
        lab, col, mk = teacher_style if model == "teacher" else (style.label(model), style.color(model), style.marker(model))
        dx = (k - (len(models) - 1) / 2) * 0.03                  # small offset so that the intervals do not overlap
        b.plot([x[s] + dx for s in g.index], g["macro_f1"], marker=mk, color=col, label=lab, ms=4, lw=1.1)
        if "specimen" in g.index:
            r = g.loc["specimen"]
            b.vlines(x["specimen"] + dx, r["macro_f1_lo"], r["macro_f1_hi"], color=col, lw=0.8, alpha=0.6)
    b.set_xticks(range(len(splits_f1)))
    b.set_xticklabels([{"random": "Random\nimage-level", "session": "Capture\nsession",
                        "specimen": "Specimen\nlevel"}[s] for s in splits_f1])
    b.set_xlim(-0.3, len(splits_f1) - 0.7)
    b.set_ylabel("Test macro-F1 (specimen split: 95% CI)")
    b.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=6)
    style.panel_labels([a, b])
    return style.save(fig, path)


def cmd_split_f1(args):
    results = {"random": args.random, "session": args.session, "specimen": args.specimen}
    f1 = split_f1_table({k: v for k, v in results.items() if v})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    f1.to_csv(out / "split_f1.csv", index=False)
    leakage = pd.read_csv(args.leakage) if args.leakage and Path(args.leakage).exists() else None
    if not args.no_figure and len(f1):
        split_figure(f1, leakage, out / "split_leakage_f1")
    print(f1.pivot(index="model", columns="split", values="macro_f1").reindex(columns=SPLIT_ORDER).round(4).to_string())
    return f1


# --------------------------------------------------------------------------------------------- ablations / hybrids
ABLATION_LABELS = {"meatguard_s:scratch": "MeatGuard-S (no KD), full",
                   "meatguard_s:ablation_ir": "Stage 3: inverted residual instead of transformer",
                   "meatguard_s:ablation_identity": "Stage 3: no mixer block",
                   "meatguard_s:ablation_no_se": "Stage 4: no squeeze-and-excitation",
                   "baseline:mobilenet_v3_small": "MobileNetV3-Small (pretrained)",
                   "baseline:mobilevit_xxs": "MobileViT-XXS (pretrained hybrid)",
                   "baseline:edgenext_xx_small": "EdgeNeXt-XXS (pretrained hybrid)"}


def seed_dirs(runs):
    out = {}
    for d in Path(runs).glob("seed_*"):
        m = re.fullmatch(r"seed_(-?\d+)", d.name)
        if m:
            out[int(m.group(1))] = d
    return dict(sorted(out.items()))


def per_seed_results(runs, result_dirs=("results", "results_r1")):
    rows = []
    for seed, d in seed_dirs(runs).items():
        for rd in result_dirs:
            f = d / rd / "test_results.json"
            if not f.exists():
                continue
            for name, m in read_json(f)["models"].items():
                rows.append({"seed": seed, "model": name, "source": rd, "accuracy": m["accuracy"],
                             "macro_f1": m["macro_f1"], "spoiled_recall": m["recall_positive"], "roc_auc": m["roc_auc"],
                             "params_m": m.get("params_m"), "gmacs": m.get("gmacs"),
                             "file_size_mb": m.get("file_size_mb"), "cpu_latency_ms": m.get("cpu_latency_ms")})
    df = pd.DataFrame(rows)
    # a model evaluated in both folders counts once (the revision folder wins)
    return df.sort_values("source").drop_duplicates(["seed", "model"], keep="last") if len(df) else df


def ablation_table(per_seed, models):
    from src.stats.cluster import seed_summary
    rows = []
    for model in models:
        g = per_seed[per_seed["model"] == model]
        if g.empty:
            continue
        row = {"model": model, "label": ABLATION_LABELS.get(model, model), "n_seeds": len(g),
               "seeds": " ".join(map(str, sorted(g["seed"])))}
        for k in ("macro_f1", "accuracy", "spoiled_recall", "roc_auc"):
            s = seed_summary(g[k].to_numpy(float))
            row.update({f"{k}_mean": s["mean"], f"{k}_sd": s["sd"], f"{k}_ci_lo": s["ci_lo"], f"{k}_ci_hi": s["ci_hi"]})
        for c in ("params_m", "gmacs", "file_size_mb", "cpu_latency_ms"):
            v = pd.to_numeric(g[c], errors="coerce").dropna()
            row[c] = float(v.median()) if len(v) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def pareto(points):
    """Indices of the points not dominated in (lower cost, higher score)."""
    order = sorted(range(len(points)), key=lambda i: (points[i][0], -points[i][1]))
    front, best = [], -np.inf
    for i in order:
        if points[i][1] > best:
            front.append(i)
            best = points[i][1]
    return front


def accuracy_cost_figure(tab, path, cost="cpu_latency_ms"):
    """Macro-F1 (seed mean, seed SD bar) against cost (log scale); marker size ~ parameters; filled = pretrained."""
    import matplotlib
    matplotlib.use("Agg")
    from src.viz import style
    style.use()
    t = tab.dropna(subset=[cost, "macro_f1_mean"]).reset_index(drop=True)
    fig, ax = style.figure("single", height_mm=70)
    for _, r in t.iterrows():
        m = r["model"]
        pretrained = m.startswith(("baseline:", "teacher:"))
        col = style.color(m)
        ax.errorbar(r[cost], r["macro_f1_mean"], yerr=r["macro_f1_sd"] if np.isfinite(r["macro_f1_sd"]) else None,
                    fmt="none", ecolor=col, elinewidth=1.4, alpha=0.8)
        ax.scatter(r[cost], r["macro_f1_mean"], s=12 + 6 * np.sqrt(max(r.get("params_m") or 1, 0.05)) ** 2 / 2,
                   marker=style.marker(m), facecolor=col if pretrained else "white", edgecolor=col, lw=1, zorder=3)
        ax.annotate(style.label(m) if m in style.MODELS else ABLATION_LABELS.get(m, m), (r[cost], r["macro_f1_mean"]),
                    xytext=(3, 2), textcoords="offset points", fontsize=5.5)
    front = pareto(list(zip(t[cost], t["macro_f1_mean"])))
    fr = t.loc[front].sort_values(cost)
    ax.step(fr[cost], fr["macro_f1_mean"], where="post", color=style.OKABE_ITO["grey"], lw=0.8, ls="--", zorder=1)
    ax.set_xscale("log")
    ax.set_xlabel({"cpu_latency_ms": "CPU latency, 1 thread (ms, log scale)", "gmacs": "GMACs (log scale)",
                   "params_m": "Parameters (M, log scale)"}.get(cost, cost))
    ax.set_ylabel("Test macro-F1 (mean ± SD over seeds)")
    return style.save(fig, path)


def cmd_ablations(args):
    per_seed = per_seed_results(args.runs)
    if per_seed.empty:
        raise FileNotFoundError(f"No test_results.json under {args.runs}/seed_*/results*/")
    abl = [m for m in ABLATION_LABELS if m in set(per_seed["model"])]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(out / "per_seed_all_models.csv", index=False)
    tab = ablation_table(per_seed, abl)
    tab.to_csv(out / "ablation_table.csv", index=False)
    everything = ablation_table(per_seed, sorted(set(per_seed["model"])))
    everything.to_csv(out / "all_models_over_seeds.csv", index=False)
    if not args.no_figure:
        keep = everything[~everything["model"].isin(["meatguard_s:int8", "meatguard_s:deployed"])]
        accuracy_cost_figure(keep, out / "accuracy_cost", args.cost)
    pd.set_option("display.width", 250)
    print(tab[["label", "n_seeds", "macro_f1_mean", "macro_f1_sd", "params_m", "gmacs", "cpu_latency_ms"]]
          .round(4).to_string(index=False))
    return tab


# --------------------------------------------------------------------------------------------- split sweep
def sweep_row(name, groups_report, results, settings=None):
    rep = read_json(groups_report)
    st = settings or rep.get("settings", {})
    res = rep.get("residual_leakage", {}).get("test|same_class", {})
    n = res.get("n") or np.nan
    row = {"setting": name, "min_inliers": st.get("min_inliers"), "min_cos": st.get("min_cos"),
           "n_groups": rep.get("n_groups"), "largest_group": rep.get("largest_group"),
           "groups_spanning_sessions": rep.get("groups_spanning_sessions"),
           "test_residual_ge15": res.get("inliers>=15", np.nan) / n, "test_residual_ge20": res.get("inliers>=20", np.nan) / n}
    counts = rep.get("counts", {})
    for split in ("train", "val", "test"):
        row[f"n_{split}"] = sum(int(c.get(split, 0)) for c in counts.values()) if counts else np.nan
    if results and Path(results).exists():
        for model, m in read_json(results)["models"].items():
            row[f"{canonical_model(model)}_macro_f1"] = m["macro_f1"]
    return row


def cmd_split_sweep(args):
    rows = [sweep_row("default (20, 0.7)", args.default_report, args.default_results)]
    for d in sorted(Path(args.sweep).glob("*/")):
        rep = d / "groups_report.json"
        if not rep.exists():
            continue
        res = d / "runs" / "seed_42" / "results" / "test_results.json"
        rows.append(sweep_row(d.name, rep, res))
    tab = pd.DataFrame(rows)
    keep = [c for c in tab.columns if not c.endswith("_macro_f1") or any(k in c for k in args.models)]
    tab = tab[keep]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    tab.to_csv(args.out, index=False)
    pd.set_option("display.width", 250)
    print(tab.round(4).to_string(index=False))
    return tab


# --------------------------------------------------------------------------------------------- XAI fills
def fills_table(stats_dirs):
    """stats_dirs: {fill: folder with table7_differences.csv}."""
    rows = []
    for fill, d in stats_dirs.items():
        f = Path(d) / "table7_differences.csv"
        if not f.exists():
            print(f"[xai-fills] {f} not found, skipped")
            continue
        t = pd.read_csv(f)
        t = t[t["measure"].isin(["deletion_auc", "insertion_auc"])]
        rows.append(t.assign(fill=fill))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def fills_figure(tab, path):
    import matplotlib
    matplotlib.use("Agg")
    from src.viz import style
    style.use()
    fills = [f for f in ("mean", "blur", "noise") if f in set(tab["fill"])]
    classes = [c for c in ("fresh", "spoiled") if c in set(tab["predicted_class"])]
    methods = ["gradcam", "occlusion", "shap"]
    mcol = {"gradcam": style.OKABE_ITO["vermillion"], "occlusion": style.OKABE_ITO["blue"], "shap": style.OKABE_ITO["green"]}
    fig, axes = style.figure("double", height_mm=30 + 22 * len(classes), nrows=len(classes), ncols=2, sharey="row",
                             squeeze=False)
    for i, cls in enumerate(classes):
        for j, (meas, name) in enumerate((("deletion_auc", "Deletion AUC − random (lower = faithful)"),
                                          ("insertion_auc", "Insertion AUC − random (higher = faithful)"))):
            ax = axes[i, j]
            sub = tab[(tab["predicted_class"] == cls) & (tab["measure"] == meas)]
            for k, meth in enumerate(methods):
                for f_i, fill in enumerate(fills):
                    r = sub[(sub["method"] == meth) & (sub["fill"] == fill)]
                    if r.empty:
                        continue
                    r = r.iloc[0]
                    x = f_i + (k - 1) * 0.22
                    ax.vlines(x, r["diff_lo"], r["diff_hi"], color=mcol[meth], lw=1.2)
                    ax.plot(x, r["diff"], "o", color=mcol[meth], ms=3.5, label=meth if (f_i == 0 and i == 0 and j == 0) else None)
            ax.axhline(0, color="k", lw=0.6)
            ax.set_xticks(range(len(fills)))
            ax.set_xticklabels([{"mean": "Mean colour", "blur": "Blurred image", "noise": "Noise"}[f] for f in fills])
            ax.set_title(f"Predicted {cls}: {name}", fontsize=7)
    axes[0, 0].legend(["Grad-CAM", "Occlusion", "SHAP"], loc="best", fontsize=6)
    style.panel_labels(axes.ravel())
    return style.save(fig, path)


def cmd_xai_fills(args):
    dirs = dict(s.split("=", 1) for s in args.stats)
    tab = fills_table(dirs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tab.to_csv(out / "xai_fills_differences.csv", index=False)
    if len(tab) and not args.no_figure:
        fills_figure(tab[tab["predicted_class"] != "all"], out / "figure5e_fills")
    print(tab[["fill", "predicted_class", "method", "measure", "diff", "diff_lo", "diff_hi", "p_clustered_wilcoxon"]]
          .round(4).to_string(index=False) if len(tab) else "no tables found")
    return tab


# --------------------------------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("random-split")
    p.add_argument("--specimens", default="runs/specimen_check/specimens.csv")
    p.add_argument("--out", default="runs_specimen/R1/random_split/random_split.csv")
    p.add_argument("--seed", type=int, default=42)
    p = sub.add_parser("split-f1")
    p.add_argument("--random", default="runs_random/seed_42/results/test_results.json")
    p.add_argument("--session", default="runs/results/test_results.json")
    p.add_argument("--specimen", default="runs_specimen/seed_42/results/test_results.json")
    p.add_argument("--leakage", default="runs_specimen/R1/leakage/leakage_table.csv")
    p.add_argument("--out", default="runs_specimen/R1/leakage")
    p.add_argument("--no-figure", action="store_true")
    p = sub.add_parser("ablations")
    p.add_argument("--runs", default="runs_specimen")
    p.add_argument("--out", default="runs_specimen/R1/ablations")
    p.add_argument("--cost", default="cpu_latency_ms", choices=["cpu_latency_ms", "gmacs", "params_m"])
    p.add_argument("--no-figure", action="store_true")
    p = sub.add_parser("split-sweep")
    p.add_argument("--sweep", default="runs_specimen/R1/split_sweep", help="one folder per setting")
    p.add_argument("--default-report", default="runs/specimen_check/groups_report.json")
    p.add_argument("--default-results", default="runs_specimen/seed_42/results/test_results.json")
    p.add_argument("--models", nargs="+", default=["baseline:mobilenet_v3_small", "meatguard_s:scratch"])
    p.add_argument("--out", default="runs_specimen/R1/split_sweep/split_sensitivity.csv")
    p = sub.add_parser("xai-fills")
    p.add_argument("--stats", nargs="+", required=True, help="fill=folder of src.xai_stats output, e.g. mean=...")
    p.add_argument("--out", default="runs_specimen/R1/xai_fills")
    p.add_argument("--no-figure", action="store_true")
    args = ap.parse_args(argv)
    return {"random-split": cmd_random_split, "split-f1": cmd_split_f1, "ablations": cmd_ablations,
            "split-sweep": cmd_split_sweep, "xai-fills": cmd_xai_fills}[args.cmd](args)


if __name__ == "__main__":
    main()
