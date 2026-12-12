"""The shared figure style: printed size, distinct model colours, and the files written."""
import matplotlib
matplotlib.use("Agg")
from PIL import Image

from src.viz import style


def test_model_colours_distinct_and_known():
    colours = [style.color(m) for m in style.MODEL_ORDER]
    assert len(set(colours)) == len(colours)
    assert style.color("unknown:model") == style.OKABE_ITO["grey"]


def test_save_writes_print_size(tmp_path):
    style.use()
    fig, ax = style.figure("single", height_mm=50)
    style.dual_ci(ax, 0, 0.86, seed_ci=(0.85, 0.87), group_ci=(0.76, 0.92), color=style.color("meatguard_s:pruned"))
    files = style.save(fig, tmp_path / "demo")
    assert {f.suffix for f in files} == {".pdf", ".tiff", ".png"} and all(f.stat().st_size > 0 for f in files)
    w_px, _ = Image.open(tmp_path / "demo.tiff").size
    assert w_px / 600 * 25.4 <= 84 + 1                  # bbox_inches=tight may trim, never widen
