"""Shape-cue intervention test (revision R1, reviewer comment 8).

The explanation analysis suggests that the models use how much of the frame the meat fills (spoiled close-ups are
rarer than fresh ones: the median meat-mask area differs between the classes) rather than only colour and texture.
This script changes the framing of the *test* images while keeping the meat itself, and measures how the predicted
probability of "spoiled" moves. If the decisions follow the framing, the correct-classification rates fall.

Interventions (on the 224 x 224 crops and their SAM masks in the crop frame):
  spoiled_tight       spoiled images: square crop around the mask's bounding box without the 8 % margin
                      (as the cropping step, pad = 0), resized to 224;
  spoiled_inscribed   spoiled images: the largest square inside the mask, so the meat fills the whole frame as in
                      fresh close-ups, resized to 224;
  spoiled_resample    control for spoiled_inscribed: the original image downscaled by the same zoom factor and
                      upscaled again, i.e. the same loss of resolution without changing the composition;
  fresh_shrink        fresh images whose mask area exceeds the target: the whole crop scaled down, centred on a
                      mean-colour canvas, until the mask area equals the target (default: the median mask area of
                      the spoiled test images);
  fill_noise          all images: the background (outside the mask) replaced by uniform colour noise;
  fill_texture        all images: the background replaced by a blurred continuation of the meat (inpainting,
                      Gaussian sigma 8 px), which removes the grey-background cue without adding a new colour.

Every torch model under <runs>/seed_<s>/ (teacher, baselines, MeatGuard-S variants) is evaluated for each --seeds.
Statistics per model and intervention, on the images of the targeted class: the change in the correct-classification
rate (recall of spoiled / specificity for fresh) and in the mean P(spoiled), averaged over seeds, with 95 % CIs from
resampling specimen groups; a Wilcoxon signed-rank test on the paired probabilities over images and a clustered one
on the specimen-group means; and the per-seed changes (sign consistency).

Writes to --out (default <runs>/R1/shape_cue/): conditions.csv (per image: mask area, zoom factors, which
interventions apply), per_image.csv (seed, model, path, condition, p_spoiled), shape_cue_summary.csv,
shape_cue_per_seed.csv, summary.json, and the figures shape_cue_dumbbell.{pdf,tiff,png} and
shape_cue_examples.{pdf,tiff,png}.

Usage:
    python -m src.shape_cue_test --data /content/data/full/full/crops --masks /content/data/full/full/masks \\
        --split-file runs/specimen_check/specimens.csv --runs runs_specimen --seeds 42 0 1 2 3
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BG_FILL = (124, 116, 104)                       # src.data.segment_meat.BG_FILL: the ImageNet mean colour
SIZE = 224
POSITIVE = "Spoiled_CowMeat"
# condition -> class it applies to (None = both classes)
CONDITIONS = {"spoiled_tight": 1, "spoiled_inscribed": 1, "spoiled_resample": 1, "fresh_shrink": 0,
              "fill_noise": None, "fill_texture": None}


# --------------------------------------------------------------------------------------------- image operations
def _resize(img, size):
    import cv2
    size = (int(size[0]), int(size[1])) if isinstance(size, (tuple, list)) else (int(size), int(size))
    interp = cv2.INTER_AREA if size[0] < img.shape[1] else cv2.INTER_LINEAR
    return cv2.resize(img, size, interpolation=interp)


def square_window(mask, pad=0.0):
    """(x0, y0, side) of the square around the mask enlarged by `pad` per side and kept inside the frame
    (the rule of src.data.segment_meat.crop_window)."""
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    side = min(int(max(y1 - y0, x1 - x0) * (1 + 2 * pad)), max(h, w))
    side = max(side, 1)
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    x0 = int(np.clip(cx - side // 2, 0, max(w - side, 0)))
    y0 = int(np.clip(cy - side // 2, 0, max(h - side, 0)))
    return x0, y0, side


def tight_crop(img, mask):
    """Square crop around the mask without margin, resized to the input size; returns (image, zoom)."""
    x0, y0, side = square_window(mask, 0.0)
    return _resize(img[y0:y0 + side, x0:x0 + side], SIZE), SIZE / side


def inscribed_square(mask, min_side=16):
    """(x0, y0, side) of the largest axis-aligned square inside the mask, or None if it is smaller than min_side."""
    import cv2
    m = np.pad(mask.astype(np.uint8), 1)                       # the frame edge counts as outside
    d = cv2.distanceTransform(m, cv2.DIST_C, 3)[1:-1, 1:-1]     # chessboard distance to the nearest outside pixel
    r = int(d.max())
    if r < 1:
        return None
    side = 2 * r - 1
    if side < min_side:
        return None
    cy, cx = np.unravel_index(int(np.argmax(d)), d.shape)
    return int(cx - (r - 1)), int(cy - (r - 1)), side


def inscribed_crop(img, mask, min_side=16):
    sq = inscribed_square(mask, min_side)
    if sq is None:
        return None, None
    x0, y0, side = sq
    return _resize(img[y0:y0 + side, x0:x0 + side], SIZE), SIZE / side


def resample_control(img, zoom):
    """The image downscaled by `zoom` and upscaled again: the resolution loss of a crop, without the crop."""
    small = max(2, int(round(SIZE / zoom)))
    return _resize(_resize(img, small), SIZE)


def shrink(img, mask, target_area):
    """Scale the whole crop down on a mean-colour canvas until the mask covers `target_area` of the frame.
    Returns (image, new area, scale), or (None, area, 1.0) when the mask is already at most the target."""
    area = float(mask.mean())
    if area <= target_area:
        return None, area, 1.0
    scale = float(np.sqrt(target_area / area))
    n = max(2, int(round(SIZE * scale)))
    canvas = np.empty((SIZE, SIZE, 3), np.uint8)
    canvas[:] = BG_FILL
    o = (SIZE - n) // 2
    canvas[o:o + n, o:o + n] = _resize(img, n)
    small_mask = _resize(mask.astype(np.uint8) * 255, n) > 127
    return canvas, float(small_mask.sum()) / SIZE ** 2, scale


def fill_background(img, mask, kind, rng):
    """Replace the pixels outside the mask: uniform colour noise, or a blurred inpainted continuation of the meat."""
    import cv2
    out = img.copy()
    bg = ~mask
    if kind == "noise":
        out[bg] = rng.integers(0, 256, (int(bg.sum()), 3), dtype=np.uint8)
    elif kind == "texture":
        filled = cv2.inpaint(np.ascontiguousarray(img), bg.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)
        filled = cv2.GaussianBlur(filled, (0, 0), 8)
        out[bg] = filled[bg]
    else:
        raise ValueError(kind)
    return out


def interventions(img, mask, label, target_area, rng):
    """{condition: image} for the interventions that apply to this image, and its metadata row."""
    out, meta = {"original": img}, {"mask_area": float(mask.mean())}
    if mask.sum() == 0:                                         # no mask: only the original
        return out, {**meta, "no_mask": True}
    if label == 1:
        out["spoiled_tight"], meta["tight_zoom"] = tight_crop(img, mask)
        ins, zoom = inscribed_crop(img, mask)
        meta["inscribed_zoom"] = zoom
        if ins is not None:
            out["spoiled_inscribed"] = ins
            out["spoiled_resample"] = resample_control(img, zoom)
    else:
        small, new_area, scale = shrink(img, mask, target_area)
        meta.update(shrink_scale=scale, shrunk_area=new_area)
        if small is not None:
            out["fresh_shrink"] = small
    out["fill_noise"] = fill_background(img, mask, "noise", rng)
    out["fill_texture"] = fill_background(img, mask, "texture", rng)
    return out, meta


# --------------------------------------------------------------------------------------------- models
def torch_models(seed_dir):
    """{name: (kind, path)} of the PyTorch models of one seed run (TFLite models are skipped)."""
    from src.evaluate import find_models
    return {n: v for n, v in find_models(seed_dir).items() if v[0] != "tflite"}


def load(kind, path, device):
    if kind == "torch-teacher":
        from src.model.teacher import load_teacher
        return load_teacher(path, map_location=device)[0].to(device).eval()
    from src.train_student import load_student
    return load_student(path, device).to(device).eval()


def predict_uint8(model, images, device, batch=128):
    """P(spoiled) for a (N, 224, 224, 3) uint8 array, with the evaluation normalisation."""
    import torch
    from src.data.transforms import MEAN, STD
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    out = []
    with torch.no_grad():
        for s in range(0, len(images), batch):
            x = torch.from_numpy(images[s:s + batch]).to(device).permute(0, 3, 1, 2).float().div(255)
            out.append(torch.softmax(model((x - mean) / std).float(), dim=1)[:, 1].cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


# --------------------------------------------------------------------------------------------- statistics
def summarise(per_image, labels, groups, rng, n_boot=5000):
    """Per model and intervention: change in the correct rate and in mean P(spoiled), averaged over seeds.

    per_image: columns seed, model, path, condition, p_spoiled. labels, groups: Series indexed by path.
    Returns (summary, per_seed) DataFrames.
    """
    from scipy.stats import wilcoxon
    from src.stats.cluster import seed_summary
    from src.xai_stats import clustered_wilcoxon, group_boot

    wide = per_image.pivot_table(index=["model", "seed", "path"], columns="condition", values="p_spoiled")
    rows, seed_rows = [], []
    for model, wm in wide.groupby(level="model"):
        for cond, cls in CONDITIONS.items():
            if cond not in wm.columns:
                continue
            for c in ([cls] if cls is not None else [0, 1]):
                part = wm[["original", cond]].dropna()
                paths = part.index.get_level_values("path")
                part = part[(labels.reindex(paths).to_numpy() == c)]
                if part.empty:
                    continue
                correct = lambda p: (p > 0.5) if c == 1 else (p <= 0.5)
                d_ok = correct(part[cond]).astype(float) - correct(part["original"]).astype(float)
                d_p = part[cond] - part["original"]
                per_seed = pd.DataFrame({"ok_before": correct(part["original"]).astype(float),
                                         "ok_after": correct(part[cond]).astype(float), "d_p": d_p})
                by_seed = per_seed.groupby(level="seed").mean()
                for seed, r in by_seed.iterrows():
                    seed_rows.append({"model": model, "condition": cond, "class": "spoiled" if c else "fresh",
                                      "seed": seed, "rate_before": r["ok_before"], "rate_after": r["ok_after"],
                                      "delta_rate": r["ok_after"] - r["ok_before"], "delta_p": r["d_p"]})
                # average over seeds per image, then resample specimen groups
                img = pd.DataFrame({"d_ok": d_ok, "d_p": d_p, "before": correct(part["original"]).astype(float),
                                    "p_before": part["original"], "p_after": part[cond]}).groupby(level="path").mean()
                g = groups.reindex(img.index).to_numpy()
                est, lo, hi = group_boot(img["d_ok"], g, rng, n_boot)
                pest, plo, phi = group_boot(img["d_p"], g, rng, n_boot)
                nz = img["d_p"].to_numpy()
                p_img = float(wilcoxon(nz).pvalue) if np.any(nz != 0) else np.nan
                p_grp, n_grp = clustered_wilcoxon(img["d_p"].to_numpy(), g)
                s = seed_summary(by_seed["ok_after"] - by_seed["ok_before"])
                rows.append({"model": model, "condition": cond, "class": "spoiled" if c else "fresh",
                             "rate": "spoiled recall" if c else "fresh specificity",
                             "n_images": len(img), "n_groups": int(n_grp), "n_seeds": int(len(by_seed)),
                             "rate_before": float(img["before"].mean()), "rate_after": float(img["before"].mean() + est),
                             "delta_rate": est, "delta_rate_lo": lo, "delta_rate_hi": hi,
                             "mean_p_before": float(img["p_before"].mean()), "mean_p_after": float(img["p_after"].mean()),
                             "delta_p": pest, "delta_p_lo": plo, "delta_p_hi": phi,
                             "p_wilcoxon_images": p_img, "p_wilcoxon_groups": p_grp,
                             "seeds_rate_down": int((by_seed["ok_after"] < by_seed["ok_before"]).sum()),
                             "delta_rate_seed_sd": s["sd"]})
    return pd.DataFrame(rows), pd.DataFrame(seed_rows)


# --------------------------------------------------------------------------------------------- figures
def dumbbell(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    from src.viz import style
    style.use()
    panels = [("spoiled_tight", "spoiled", "Spoiled recall", "tight crop"),
              ("spoiled_inscribed", "spoiled", "Spoiled recall", "meat fills the frame"),
              ("fresh_shrink", "fresh", "Fresh specificity", "meat shrunk")]
    panels = [p for p in panels if ((summary["condition"] == p[0]) & (summary["class"] == p[1])).any()]
    models = [m for m in style.MODEL_ORDER if m in set(summary["model"])] + \
             sorted(set(summary["model"]) - set(style.MODEL_ORDER))
    fig, axes = style.figure("double", height_mm=14 + 7 * len(models), ncols=len(panels), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (cond, cls, xlabel, title) in zip(axes, panels):
        sub = summary[(summary["condition"] == cond) & (summary["class"] == cls)].set_index("model")
        for y, m in enumerate(models):
            if m not in sub.index:
                continue
            r, col = sub.loc[m], style.color(m)
            ax.plot([r["rate_before"], r["rate_after"]], [y, y], color=col, lw=1.2, alpha=0.7)
            ax.hlines(y, r["rate_before"] + r["delta_rate_lo"], r["rate_before"] + r["delta_rate_hi"],
                      color=col, lw=0.8, alpha=0.6)
            ax.plot(r["rate_before"], y, marker="o", mfc="white", mec=col, ms=4, ls="none")
            ax.plot(r["rate_after"], y, marker=style.marker(m), color=col, ms=4.5, mec="white", mew=0.4, ls="none")
        ax.set_title(f"{xlabel}: original → {title}")
        ax.set_xlabel(xlabel)
        ax.set_xlim(-0.02, 1.02)
    axes[0].set_yticks(range(len(models)))
    axes[0].set_yticklabels([style.label(m) for m in models])
    axes[0].invert_yaxis()
    style.panel_labels(axes)
    return style.save(fig, path)


def examples_figure(examples, path):
    """examples: list of (title, uint8 image, p_spoiled)."""
    import matplotlib
    matplotlib.use("Agg")
    from src.viz import style
    style.use()
    fig, axes = style.figure("double", height_mm=44, ncols=len(examples))
    for ax, (title, img, p) in zip(np.atleast_1d(axes), examples):
        ax.imshow(img)
        ax.set_title(f"{title}\nP(spoiled) = {p:.2f}", fontsize=7)
        ax.axis("off")
    return style.save(fig, path)


# --------------------------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="crops/ ImageFolder root")
    ap.add_argument("--masks", default=None, help="masks/ root (default: <data>/../masks)")
    ap.add_argument("--split-file", required=True, help="specimens.csv (session = specimen group)")
    ap.add_argument("--runs", default="runs_specimen", help="folder with seed_<s>/")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--models", nargs="*", default=None, help="model names to keep (default: all torch models)")
    ap.add_argument("--target-area", type=float, default=None,
                    help="mask area of the shrunk fresh images (default: median of the spoiled test images)")
    ap.add_argument("--out", default=None, help="default: <runs>/R1/shape_cue")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=0, help="first N test images per class only (smoke test)")
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--rng-seed", type=int, default=0)
    args = ap.parse_args(argv)

    from PIL import Image
    from src.data.segment_meat import load_cropped_mask
    from src.train_teacher import resolve_device

    device = resolve_device(args.device)
    data_dir = Path(args.data)
    masks_dir = Path(args.masks) if args.masks else data_dir.parent / "masks"
    out = Path(args.out) if args.out else Path(args.runs) / "R1" / "shape_cue"
    out.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(args.split_file)
    test = table[table["split"] == "test"].sort_values("path").reset_index(drop=True)
    test["label"] = (test["class"] == POSITIVE).astype(int)
    if args.limit:
        test = test.groupby("label", group_keys=False).head(args.limit).reset_index(drop=True)

    # ---- images, masks and the target area
    imgs, masks = [], []
    for rel in test["path"]:
        img = Image.open(data_dir / rel).convert("RGB")
        if img.size != (SIZE, SIZE):
            img = img.resize((SIZE, SIZE), Image.BILINEAR)
        imgs.append(np.asarray(img))
        masks.append(load_cropped_mask((masks_dir / rel).with_suffix(".png")))
    areas = np.array([m.mean() for m in masks])
    target = args.target_area or float(np.median(areas[(test["label"] == 1).to_numpy()]))
    print(f"{len(test)} test images; median mask area fresh {np.median(areas[test['label'] == 0]):.3f}, "
          f"spoiled {np.median(areas[test['label'] == 1]):.3f}; shrink target {target:.3f}")

    rng = np.random.default_rng(args.rng_seed)
    by_cond, meta_rows = {}, []
    for i, rel in enumerate(test["path"]):
        conds, meta = interventions(imgs[i], masks[i], int(test.at[i, "label"]), target, rng)
        meta_rows.append({"path": rel, "label": int(test.at[i, "label"]), "group": test.at[i, "session"],
                          **meta, **{c: c in conds for c in CONDITIONS}})
        for c, im in conds.items():
            by_cond.setdefault(c, ([], []))
            by_cond[c][0].append(rel)
            by_cond[c][1].append(im)
    meta = pd.DataFrame(meta_rows)
    meta.to_csv(out / "conditions.csv", index=False)
    stacks = {c: (paths, np.stack(ims)) for c, (paths, ims) in by_cond.items()}
    print({c: len(p) for c, (p, _) in stacks.items()})

    # ---- predictions
    rows = []
    for seed in args.seeds:
        seed_dir = Path(args.runs) / f"seed_{seed}"
        models = torch_models(seed_dir)
        if args.models:
            models = {n: v for n, v in models.items() if n in args.models}
        if not models:
            print(f"seed {seed}: no torch models in {seed_dir}, skipped")
            continue
        for name, (kind, path) in models.items():
            model = load(kind, path, device)
            for c, (paths, ims) in stacks.items():
                p = predict_uint8(model, ims, device)
                rows.append(pd.DataFrame({"seed": seed, "model": name, "path": paths, "condition": c, "p_spoiled": p}))
            print(f"seed {seed} {name}: done")
            del model
    if not rows:
        raise FileNotFoundError(f"No models found for seeds {args.seeds} under {args.runs}")
    per_image = pd.concat(rows, ignore_index=True)
    per_image.to_csv(out / "per_image.csv", index=False)

    # ---- statistics
    labels = test.set_index("path")["label"]
    groups = test.set_index("path")["session"]
    summary, per_seed = summarise(per_image, labels, groups, np.random.default_rng(args.rng_seed), args.n_boot)
    summary.to_csv(out / "shape_cue_summary.csv", index=False)
    per_seed.to_csv(out / "shape_cue_per_seed.csv", index=False)
    info = {"n_test_images": int(len(test)), "n_groups": int(test["session"].nunique()), "seeds": args.seeds,
            "target_area": target, "median_mask_area": {"fresh": float(np.median(areas[test["label"] == 0])),
                                                        "spoiled": float(np.median(areas[test["label"] == 1]))},
            "applied": {c: int(meta[c].sum()) for c in CONDITIONS}, "n_boot": args.n_boot,
            "conditions": {c: ("both classes" if v is None else ("spoiled" if v else "fresh"))
                           for c, v in CONDITIONS.items()}}
    figs = dumbbell(summary, out / "shape_cue_dumbbell")

    # ---- example strip: the spoiled and the fresh image closest to their class's median mask area (not chosen by
    # effect size), with P(spoiled) of the reference model of the first seed
    ref = "meatguard_s:pruned" if "meatguard_s:pruned" in set(per_image["model"]) else per_image["model"].iloc[0]
    pi = per_image[(per_image["model"] == ref) & (per_image["seed"] == per_image["seed"].iloc[0])]
    p_of = lambda rel, c: float(pi.loc[(pi["path"] == rel) & (pi["condition"] == c), "p_spoiled"].iloc[0])
    ex = []
    for lab, conds in ((1, ["original", "spoiled_tight", "spoiled_inscribed"]), (0, ["original", "fresh_shrink"])):
        cand = meta[(meta["label"] == lab) & meta[conds[-1]]]
        if cand.empty:
            continue
        rel = cand.iloc[(cand["mask_area"] - cand["mask_area"].median()).abs().argsort().iloc[0]]["path"]
        for c in conds:
            paths, ims = stacks[c]
            ex.append((f"{'Spoiled' if lab else 'Fresh'}, {c.replace('_', ' ')}", ims[paths.index(rel)], p_of(rel, c)))
    if ex:
        figs += examples_figure(ex, out / "shape_cue_examples")
        info["example_model"] = ref
    info["figures"] = [Path(f).name for f in figs]
    (out / "summary.json").write_text(json.dumps(info, indent=2))
    pd.set_option("display.width", 250)
    print(summary[["model", "condition", "class", "n_images", "rate_before", "rate_after", "delta_rate",
                   "delta_rate_lo", "delta_rate_hi", "p_wilcoxon_groups"]].round(3).to_string(index=False))
    print(f"Wrote {out}")
    return summary


if __name__ == "__main__":
    main()
