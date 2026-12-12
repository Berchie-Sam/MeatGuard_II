"""Effect of each compression step (revision R1, reviewer comment 7).

Collects, for the primary run (default runs_specimen/), one row per step
    distilled FP32 -> pruned, before fine-tuning -> pruned + fine-tuned FP32 -> full INT8 -> deployed INT8
with parameters, multiply-accumulates (GMACs, Torch-Pruning count; GFLOPs = 2 x GMACs), file size, CPU latency,
validation and test macro-F1 and spoiled recall. Everything is read from the files the pipeline wrote, except the
test metrics of the pruned model before fine-tuning, which no step saved: with --eval-before-ft the distilled
checkpoint is pruned again (L1-magnitude pruning is deterministic; the cost is checked against the stored one) and
evaluated on the test split. On-device latencies can be joined from a CSV (--device-latency, columns step,
median_ms).

Also writes the channels per stage before and after pruning (from pruned/summary.json, or pruning_report.csv) and,
when `student/prune_sweep/amount_<a>/` runs exist, the pruning-ratio sweep table and figure (validation only).

Usage:
    python -m src.compression_table --run runs_specimen --out runs_specimen/R1/compression
    python -m src.compression_table --run runs_specimen --data <crops> --split-file <specimens.csv> --eval-before-ft
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

STEPS = [("distilled", "meatguard_s:distilled", "Distilled, FP32"),
         ("pruned_before_ft", None, "Pruned, before fine-tuning"),
         ("pruned", "meatguard_s:pruned", "Pruned + fine-tuned, FP32"),
         ("int8", "meatguard_s:int8", "Full INT8"),
         ("deployed", "meatguard_s:deployed", "Deployed INT8 (mixed precision)")]


def read_json(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else {}


def deployed_validation(run, size_mb):
    """Validation metrics of the deployed variant: the quantisation variant whose file size matches the deployed
    model (src.quantize_variants writes one summary.csv per variant search)."""
    if size_mb is None:
        return {}, None
    best = None
    for f in (Path(run) / "student" / "export").glob("quant_variants*/summary.csv"):
        t = pd.read_csv(f)
        t = t[t["size_mb"].notna() & t["macro_f1"].notna()]
        for _, r in t.iterrows():
            d = abs(float(r["size_mb"]) - size_mb)
            if d <= 0.01 and (best is None or d < best[0]):
                best = (d, {"macro_f1": r["macro_f1"], "recall_positive": r["recall_positive"]},
                        f"{f.parent.name}/{r['variant']}")
    return (best[1], best[2]) if best else ({}, None)


def steps_table(run, before_ft_test=None, device_latency=None):
    run = Path(run)
    dist = read_json(run / "student" / "distilled" / "summary.json")
    pruned = read_json(run / "student" / "pruned" / "summary.json")
    export = read_json(run / "student" / "export" / "summary.json")
    test = read_json(run / "results" / "test_results.json").get("models", {})
    rows = []
    for key, model, label in STEPS:
        t = test.get(model, {}) if model else (before_ft_test or {})
        row = {"step": key, "label": label, "params_m": None, "gmacs": None, "file_size_mb": t.get("file_size_mb"),
               "cpu_latency_ms": t.get("cpu_latency_ms"), "val_macro_f1": None, "val_spoiled_recall": None,
               "test_macro_f1": t.get("macro_f1"), "test_spoiled_recall": t.get("recall_positive"),
               "test_accuracy": t.get("accuracy"), "source_val": None}
        if key == "distilled":
            row.update(params_m=dist.get("params_m"), gmacs=dist.get("gmacs"), source_val="distilled/summary.json")
            v = dist.get("val") or {}
        elif key == "pruned_before_ft":
            c = pruned.get("cost_after", {})
            row.update(params_m=c.get("params_m"), gmacs=c.get("gmacs"),
                       source_val="pruned/summary.json: val_after_pruning_before_finetune")
            v = pruned.get("val_after_pruning_before_finetune") or {}
        elif key == "pruned":
            c = pruned.get("cost_after", {})
            row.update(params_m=c.get("params_m"), gmacs=c.get("gmacs"), source_val="pruned/summary.json")
            v = pruned.get("val") or {}
        elif key == "int8":
            c = pruned.get("cost_after", {})
            row.update(params_m=c.get("params_m"), gmacs=c.get("gmacs"), source_val="export/summary.json: val_int8")
            row["file_size_mb"] = row["file_size_mb"] or export.get("size_mb", {}).get("tflite_int8")
            v = export.get("val_int8") or {}
        else:
            c = pruned.get("cost_after", {})
            v, src = deployed_validation(run, t.get("file_size_mb"))
            row.update(params_m=c.get("params_m"), gmacs=c.get("gmacs"), source_val=src)
        row["val_macro_f1"], row["val_spoiled_recall"] = v.get("macro_f1"), v.get("recall_positive")
        rows.append(row)
    tab = pd.DataFrame(rows)
    tab["gflops"] = pd.to_numeric(tab["gmacs"], errors="coerce") * 2
    if device_latency is not None:
        lat = pd.read_csv(device_latency).set_index("step")["median_ms"]
        tab["device_latency_ms"] = tab["step"].map(lat)
    return tab


def channel_table(run):
    """Channels per stage before and after pruning."""
    run = Path(run)
    report = run / "student" / "pruned" / "pruning_report.csv"
    if report.exists():
        layers = pd.read_csv(report)
    else:
        s = read_json(run / "student" / "pruned" / "summary.json")
        after = s.get("channels_after", {})
        before = s.get("channels_before")
        if before is None:                     # runs from before the revision: channels of the unpruned architecture
            import torch.nn as nn
            from src.model.architecture import MeatGuardS
            before = {n: m.out_channels for n, m in MeatGuardS().named_modules() if isinstance(m, nn.Conv2d)}
        layers = pd.DataFrame([{"layer": n, "stage": n.split(".")[0], "channels_before": c,
                                "channels_after": after.get(n, c)} for n, c in before.items()])
        layers["removed_share"] = (1 - layers["channels_after"] / layers["channels_before"]).round(4)
    stages = layers.groupby("stage", sort=False)[["channels_before", "channels_after"]].sum().reset_index()
    stages["removed_share"] = (1 - stages["channels_after"] / stages["channels_before"]).round(4)
    stages["n_conv_layers"] = layers.groupby("stage", sort=False).size().to_numpy()
    return layers, stages


def sweep_table(run):
    rows = []
    for d in sorted((Path(run) / "student" / "prune_sweep").glob("amount_*")):
        s = read_json(d / "summary.json")
        if not s:
            continue
        f = d / "best_model.pt"
        rows.append({"amount": s["config"]["amount"], "params_m": s["cost_after"]["params_m"],
                     "gmacs": s["cost_after"]["gmacs"],
                     "file_size_mb": round(f.stat().st_size / 2 ** 20, 3) if f.exists() else None,
                     "val_macro_f1_before_pruning": s["val_before_pruning"]["macro_f1"],
                     "val_macro_f1_before_ft": s["val_after_pruning_before_finetune"]["macro_f1"],
                     "val_macro_f1_after_ft": s["val"]["macro_f1"], "val_spoiled_recall_after_ft": s["val"]["recall_positive"]})
    return pd.DataFrame(rows).sort_values("amount") if rows else pd.DataFrame()


def sweep_figure(sweep, chosen, path):
    import matplotlib
    matplotlib.use("Agg")
    from src.viz import style
    style.use()
    fig, (a, b) = style.figure("single", height_mm=80, nrows=2, sharex=True)
    col = style.color("meatguard_s:pruned")
    a.axhline(sweep["val_macro_f1_before_pruning"].iloc[0], color="k", lw=0.7, ls=":", label="Before pruning")
    a.plot(sweep["amount"], sweep["val_macro_f1_before_ft"], "o--", color=col, mfc="white", label="Pruned, before FT")
    a.plot(sweep["amount"], sweep["val_macro_f1_after_ft"], "s-", color=col, label="Pruned + fine-tuned")
    a.set_ylabel("Validation macro-F1")
    a.legend(loc="lower left")
    b.plot(sweep["amount"], sweep["gmacs"], "s-", color="k", label="GMACs")
    b.plot(sweep["amount"], sweep["params_m"], "o-", color=style.OKABE_ITO["grey"], label="Parameters (M)")
    b.set_xlabel("Share of prunable channels removed")
    b.set_ylabel("Cost")
    b.legend(loc="upper right")
    for ax in (a, b):
        ax.axvline(chosen, color=style.OKABE_ITO["grey"], lw=0.7, ls="--")
    style.panel_labels([a, b])
    return style.save(fig, path)


def evaluate_before_ft(run, data, split_file, device_name="auto", num_workers=2):
    """Re-prune the distilled checkpoint as `compress` did and evaluate it on the test split."""
    import torch
    from src.data.dataset import make_loaders
    from src.model.compression import MeatGuardPruner
    from src.train_student import load_student
    from src.train_teacher import resolve_device
    from src.utils.metrics import classification_metrics, predict
    run = Path(run)
    pruned = read_json(run / "student" / "pruned" / "summary.json")
    device = resolve_device(device_name)
    model = load_student(run / "student" / "distilled" / "best.pt", device).to(device)
    _, after = MeatGuardPruner(model).prune_conv_layers(amount=pruned["config"]["amount"])
    stored = pruned["cost_after"]
    if abs(after["params_m"] - stored["params_m"]) > 1e-6 or abs(after["gmacs"] - stored["gmacs"]) > 1e-6:
        raise ValueError(f"Re-pruning gave {after}, the stored pruned model has {stored}")
    _, _, test_loader, _ = make_loaders(data, strategy="baseline", batch_size=64, split_file=split_file,
                                        num_workers=num_workers, pin_memory=device.type == "cuda")
    y, p = predict(model, test_loader, device)
    m = classification_metrics(y, p)
    m["n_test_images"] = int(len(y))
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="runs_specimen", help="the primary run (student/, results/)")
    ap.add_argument("--out", default=None, help="default: <run>/R1/compression")
    ap.add_argument("--data", default=None)
    ap.add_argument("--split-file", default=None)
    ap.add_argument("--eval-before-ft", action="store_true", help="test metrics of the pruned model before fine-tuning")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--device-latency", default=None, help="CSV with step,median_ms (on-device latency per step)")
    ap.add_argument("--chosen-amount", type=float, default=0.3)
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out) if args.out else Path(args.run) / "R1" / "compression"
    out.mkdir(parents=True, exist_ok=True)

    before_ft = None
    cache = out / "pruned_before_ft_test.json"
    if args.eval_before_ft:
        if not (args.data and args.split_file):
            ap.error("--eval-before-ft needs --data and --split-file")
        before_ft = evaluate_before_ft(args.run, args.data, args.split_file, args.device)
        cache.write_text(json.dumps(before_ft, indent=2))
    elif cache.exists():
        before_ft = json.loads(cache.read_text())
    steps = steps_table(args.run, before_ft, args.device_latency)
    steps.to_csv(out / "compression_steps.csv", index=False)
    layers, stages = channel_table(args.run)
    layers.to_csv(out / "channels_per_layer.csv", index=False)
    stages.to_csv(out / "channels_per_stage.csv", index=False)
    sweep = sweep_table(args.run)
    figs = []
    if len(sweep):
        sweep.to_csv(out / "prune_sweep.csv", index=False)
        if not args.no_figure and len(sweep) > 1:
            figs = sweep_figure(sweep, args.chosen_amount, out / "prune_sweep")
    (out / "summary.json").write_text(json.dumps(
        {"run": str(args.run), "before_ft_test_evaluated": before_ft is not None, "sweep_amounts":
         sweep["amount"].tolist() if len(sweep) else [], "figures": [Path(f).name for f in figs],
         "note": "GMACs: multiply-accumulates counted by Torch-Pruning; GFLOPs = 2 x GMACs"}, indent=2))
    pd.set_option("display.width", 250)
    print(steps.drop(columns=["source_val"]).round(4).to_string(index=False))
    print(stages.to_string(index=False))
    if len(sweep):
        print(sweep.round(4).to_string(index=False))
    print(f"Wrote {out}")
    return steps


if __name__ == "__main__":
    main()
