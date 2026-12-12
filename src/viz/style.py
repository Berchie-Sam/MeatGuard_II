"""Shared matplotlib style for the revision (R1) figures.

One colour per model across every figure (Okabe-Ito, colour-blind safe), Springer column widths, fonts that stay
>= 8 pt at print size, and one way of drawing uncertainty: a thick bar for the seed interval and a thin bar for the
specimen-bootstrap interval.

    from src.viz import style
    style.use()
    fig, ax = style.figure("single", height_mm=60)
    style.dual_ci(ax, y=0, mean=0.86, seed_ci=(0.85, 0.87), group_ci=(0.76, 0.92), color=style.color("meatguard_s:pruned"))
    style.save(fig, "artifacts/plots/r1/seed_spread")      # .pdf + .tiff (600 dpi) + .png preview
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

MM = 1 / 25.4
WIDTH_MM = {"single": 84, "onehalf": 129, "double": 174}       # Springer column widths

# Okabe & Ito (2008) palette
OKABE_ITO = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
             "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7",
             "grey": "#999999"}

# Model keys as written by src/evaluate.py (predictions.csv / test_results.json)
MODELS = {
    "teacher:resnet50":             ("ResNet-50 (teacher)", OKABE_ITO["black"], "o"),
    "baseline:efficientnet_b0":     ("EfficientNet-B0", OKABE_ITO["blue"], "o"),
    "baseline:mobilenet_v3_small":  ("MobileNetV3-Small", OKABE_ITO["sky"], "o"),
    "baseline:shufflenet_v2_x1_0":  ("ShuffleNet V2", OKABE_ITO["green"], "o"),
    "baseline:mobilevit_xxs":       ("MobileViT-XXS", OKABE_ITO["purple"], "D"),
    "baseline:edgenext_xx_small":   ("EdgeNeXt-XXS", "#9A4F8A", "D"),
    "meatguard_s:scratch":          ("MeatGuard-S, no distillation", "#F2A65A", "s"),
    "meatguard_s:distilled":        ("MeatGuard-S, distilled", OKABE_ITO["orange"], "s"),
    "meatguard_s:pruned":           ("MeatGuard-S, pruned + FT", OKABE_ITO["vermillion"], "s"),
    "meatguard_s:int8":             ("MeatGuard-S, full INT8", "#A04000", "^"),
    "meatguard_s:deployed":         ("MeatGuard-S, deployed INT8", "#7A2E00", "^"),
}
MODEL_ORDER = list(MODELS)
CLASSES = {"fresh": OKABE_ITO["blue"], "spoiled": OKABE_ITO["orange"]}       # as in Figure 7
SPLITS = {"random": "Random image-level", "session": "Capture-session", "specimen": "Specimen-level"}


def label(model):
    return MODELS.get(model, (model, None, None))[0]


def color(model):
    return MODELS.get(model, (None, OKABE_ITO["grey"], None))[1]


def marker(model):
    return MODELS.get(model, (None, None, "o"))[2]


def use():
    """Apply the print style (sizes in points at the final printed size)."""
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5, "legend.frameon": False,
        "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "lines.linewidth": 1.0, "lines.markersize": 4,
        "axes.grid": True, "grid.linewidth": 0.4, "grid.alpha": 0.35,
        "figure.dpi": 150, "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42,           # embed TrueType fonts (editable text in the PDF)
    })


def figure(width="single", height_mm=60, **subplots_kw):
    """A figure at its printed size: width 'single' (84 mm), 'onehalf' (129 mm), 'double' (174 mm) or a number in mm."""
    w = WIDTH_MM.get(width, width) if isinstance(width, str) else width
    return plt.subplots(figsize=(w * MM, height_mm * MM), constrained_layout=True, **subplots_kw)


def dual_ci(ax, y, mean, seed_ci=None, group_ci=None, color="k", marker="o", horizontal=True, label=None, size=4):
    """Point with a thick bar for the seed interval and a thin bar for the specimen-bootstrap interval."""
    line = ax.hlines if horizontal else ax.vlines
    if group_ci is not None:
        line(y, *group_ci, color=color, lw=0.8, alpha=0.6)
    if seed_ci is not None:
        line(y, *seed_ci, color=color, lw=2.6, alpha=0.9)
    xy = (mean, y) if horizontal else (y, mean)
    ax.plot(*xy, marker=marker, color=color, ms=size, mec="white", mew=0.5, ls="none", label=label, zorder=3)


def panel_labels(axes, x=-0.02, y=1.02):
    """Bold (a), (b), ... at the top-left of each axis."""
    for i, ax in enumerate(axes):
        ax.text(x, y, f"({chr(97 + i)})", transform=ax.transAxes, fontweight="bold", ha="right", va="bottom")


def save(fig, path, formats=("pdf", "tiff", "png")):
    """Save next to each other: vector PDF, 600-dpi TIFF (LZW) for submission, 200-dpi PNG for previews."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for fmt in formats:
        out = path.with_suffix(f".{fmt}")
        kw = {"pil_kwargs": {"compression": "tiff_lzw"}} if fmt == "tiff" else {}
        fig.savefig(out, dpi=200 if fmt == "png" else 600, **kw)
        written.append(out)
    return written
