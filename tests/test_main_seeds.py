"""Seed mode of src/main.py: per-seed folders, fixed teacher, adoption of the primary run, skipping finished steps."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "config_r1.yaml"


def run(*args):
    r = subprocess.run([sys.executable, "-m", "src.main", "--config", str(CONFIG), *map(str, args)],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_all_seeds_dry_run(tmp_path):
    out = run("--all-seeds", "--dry-run", "--runs", tmp_path)
    for s in (42, 0, 1, 2, 3):
        assert f"seed_{s}" in out
        assert f"--seed {s} " in out or out.count(f"--seed {s}") > 0
    teacher_lines = [l for l in out.splitlines() if "src.train_teacher train" in l and "teacher" in l.split("--out")[1]]
    assert teacher_lines and all("--arch resnet50" in l for l in teacher_lines)      # fixed teacher per seed
    assert "src.evaluate_xai" not in out                                               # xai not in seed_runs.steps
    assert "--epochs 150" in out and "--patience 30" in out                            # paper settings (Table 4)
    assert "specimens.csv" in out


def test_overrides(tmp_path):
    out = run("--seed", 1, "--mode", "scratch", "--dry-run", "--runs", tmp_path,
              "--data", "/content/data/full/crops", "--split-file", "alt_split.csv")
    line = next(l for l in out.splitlines() if "src.train_student" in l)
    assert "--data /content/data/full/crops" in line and "--split-file alt_split.csv" in line
    assert "--seed 1" in line and "seed_1" in line


def test_non_seed_mode_unchanged(tmp_path):
    out = run("--mode", "teacher", "--dry-run", "--runs", tmp_path)
    assert "##### seed" not in out and str(tmp_path / "teacher") in out   # no per-seed folders
    assert sum("src.train_teacher train" in l for l in out.splitlines()) == 4         # all candidates


def test_adopt_primary_and_skip_finished_steps(tmp_path):
    # A finished primary run: every step's result file exists
    files = ["teacher/teacher_selection.json", "teacher/resnet50/best.pt", "student/scratch/summary.json",
             "student/distilled/summary.json", "student/pruned/summary.json", "student/export/summary.json",
             "baselines/mobilenet_v3_small/summary.json", "baselines/shufflenet_v2_x1_0/summary.json",
             "baselines/efficientnet_b0/summary.json", "results/test_results.json"]
    for f in files:
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_text(json.dumps({"stub": f}))
    seed_dir = tmp_path / "seed_42"
    (seed_dir / "results").mkdir(parents=True)          # evaluation of this seed already done, so nothing runs
    (seed_dir / "results" / "test_results.json").write_text("{}")
    out = run("--seed", 42, "--runs", tmp_path)          # not a dry run: nothing may actually be launched
    assert (seed_dir / "teacher" / "resnet50" / "best.pt").exists()
    assert (seed_dir / "student" / "pruned" / "summary.json").exists()
    assert (seed_dir / "results" / "test_results.json").read_text() == "{}"   # primary results not copied over
    assert " -m src." not in out                         # every step was skipped
    assert out.count("already done") == 7                # teacher, baselines, scratch, distill, compress, export, evaluate
