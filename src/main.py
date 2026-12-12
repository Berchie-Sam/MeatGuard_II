"""
Config-driven entry point for the MeatGuard II pipeline.

Reads configs/config.yaml (and the data / model YAMLs it points to) and runs one step, or all of them, by calling
the step scripts with the configured settings. Each step writes its results under `runs_dir`; training steps
resume from their last checkpoint when re-run, so `--mode all` can be repeated after an interruption.

Steps (in pipeline order):
    sessions   capture sessions and the session-level split          src/data/sessions.py
    segment    meat masks and crops (Grounding DINO + SAM 2.1)       src/data/segment_meat.py
    teacher    train the teacher candidates, select one on validation src/train_teacher.py
    baselines  lightweight comparison models (teacher recipe)        src/train_teacher.py --out <runs>/baselines
    scratch    MeatGuard-S without distillation (ablation)           src/train_student.py distill --no-kd
    distill    MeatGuard-S distilled from the selected teacher       src/train_student.py distill
    compress   structured pruning + fine-tuning                      src/train_student.py compress
    export     ONNX + INT8 TFLite                                    src/train_student.py export
    evaluate   test evaluation of all trained models                 src/evaluate.py
    xai        evaluation of the explanations                        src/evaluate_xai.py
    collect    zip all result files (no weights)                     src/collect_results.py
`all` runs teacher ... collect (the data steps are run once, separately).

Usage (from the repository root):
    python -m src.main --mode distill
    python -m src.main --mode all --runs runs_colab
    python -m src.main --mode all --smoke          # three batches per step, results in <runs>_smoke/
    python -m src.main --mode teacher --dry-run    # print the commands only

Multiple training seeds (revision R1; settings in the config's `seeds` and `seed_runs`):
    python -m src.main --config configs/config_r1.yaml --all-seeds          # seed_runs.steps for every seed
    python -m src.main --config configs/config_r1.yaml --seed 1 --mode distill
Each seed writes to <runs>/seed_<s>/. Seeds other than the primary one retrain only seed_runs.teacher_arch as the
teacher (selected once, on the primary seed). With seed_runs.adopt_primary, seed_<primary>/ starts as a copy of the
primary run in <runs>/, so the published models are reused rather than retrained. In seed mode a step whose result
file already exists is skipped (use --force to run it again).
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.config_manager import ConfigManager  # noqa: E402

STEPS = ["sessions", "segment", "teacher", "baselines", "scratch", "distill", "compress", "export",
         "evaluate", "xai", "collect"]
ALL = STEPS[2:]
# file written last by each step; in seed mode a step whose file exists is skipped
DONE = {"teacher": "teacher/teacher_selection.json", "scratch": "student/scratch/summary.json",
        "distill": "student/distilled/summary.json", "compress": "student/pruned/summary.json",
        "export": "student/export/summary.json", "evaluate": "results/test_results.json",
        "xai": "xai/xai_summary.json"}
ADOPT = ("teacher", "baselines", "student")            # folders copied from the primary run into seed_<primary>/


def flags(**kw):
    """--key value pairs (underscores -> dashes); True adds a bare flag, None/False are skipped."""
    out = []
    for k, v in kw.items():
        if v is None or v is False:
            continue
        out.append(f"--{k.replace('_', '-')}")
        if v is not True:
            out.append(str(v))
    return out


def reuse_teacher_run(runs, arch):
    """A baseline that was also a teacher candidate (same recipe and seed) is copied, not retrained."""
    src, dst = runs / "teacher" / arch, runs / "baselines" / arch
    if (dst / "summary.json").exists():
        return False                                    # train_teacher resumes / finishes it as usual
    if (src / "summary.json").exists():
        shutil.copytree(src, dst, dirs_exist_ok=True)
        print(f"[baselines] reusing the teacher run of {arch}")
        return True
    return False


def step_done(step, cfg, runs):
    """True when the step's final result file exists (for baselines: every configured baseline has finished)."""
    if step == "baselines":
        archs = cfg.get("baselines", [])
        return bool(archs) and all((runs / "baselines" / a / "summary.json").exists() for a in archs)
    return step in DONE and (runs / DONE[step]).exists()


def adopt_primary_run(primary, target):
    """Start seed_<primary>/ as a copy of the primary run (teacher, baselines, student; not results or xai)."""
    if any((target / d).exists() for d in ADOPT):
        return False
    copied = [d for d in ADOPT if (primary / d).is_dir()]
    for d in copied:
        shutil.copytree(primary / d, target / d)
    if copied:
        print(f"[seeds] {target} starts from the primary run in {primary}: {', '.join(copied)}")
    return bool(copied)


def commands(step, cfg, runs, smoke, seed_value=None, seed_mode=False):
    """The `python -m ...` argument lists for one step."""
    data = cfg["data_details"]
    common = flags(data=data["path"], split_file=data.get("split_file"), device=cfg.get("device", "auto"))
    workers = flags(num_workers=cfg.get("num_workers", 4))
    seed = flags(seed=cfg.get("seed", 42) if seed_value is None else seed_value)
    smoke_flag = flags(smoke=smoke)
    t, s = dict(cfg.get("teacher", {})), dict(cfg.get("training", {}))
    kd, comp, xai = cfg.get("distillation", {}), dict(cfg.get("compression", {})), cfg.get("xai", {})
    if smoke:                                           # one short epoch per training step
        t["epochs"] = s["epochs"] = comp["epochs"] = 1
    teacher_args = flags(epochs=t.get("epochs"), batch_size=t.get("batch_size"), lr=t.get("lr"),
                         weight_decay=t.get("weight_decay"), warmup_epochs=t.get("warmup_epochs"),
                         label_smoothing=t.get("label_smoothing"), patience=t.get("patience"),
                         strategy=cfg.get("augment"))
    student_args = flags(epochs=s.get("epochs"), batch_size=s.get("batch_size"), lr=s.get("lr"),
                         weight_decay=s.get("weight_decay"), warmup_epochs=s.get("warmup_epochs"),
                         patience=s.get("patience"), strategy=cfg.get("augment"))
    if step == "sessions":
        return [["src.data.sessions", *flags(src=data["source"], out=data["split_file"], seed=cfg.get("seed", 42))]]
    if step == "segment":
        return [["src.data.segment_meat", *flags(src=data["source"], out=data["root"])]]
    if step == "teacher":
        out = flags(out=runs / "teacher")
        archs = t.get("archs", [])
        fixed = cfg.get("seed_runs", {}).get("teacher_arch")
        if seed_mode and fixed:                         # the architecture was selected once, on the primary seed
            archs = [fixed]
        return ([["src.train_teacher", "train", *flags(arch=a), *common, *out, *workers, *seed, *teacher_args,
                  *smoke_flag] for a in archs] +
                [["src.train_teacher", "select", *common, *out, *workers]])
    if step == "baselines":
        archs = [a for a in cfg.get("baselines", []) if not reuse_teacher_run(runs, a)]
        return [["src.train_teacher", "train", *flags(arch=a), *common, *flags(out=runs / "baselines"), *workers,
                 *seed, *teacher_args, *smoke_flag] for a in archs]
    if step in ("scratch", "distill"):
        extra = (flags(no_kd=True) if step == "scratch" else
                 flags(teacher=runs / "teacher" / "teacher_selection.json", alpha=kd.get("alpha"),
                       temperature=kd.get("temperature"), beta=kd.get("beta")))
        return [["src.train_student", "distill", *common, *flags(out=runs / "student"), *workers, *seed,
                 *student_args, *extra, *smoke_flag]]
    if step == "compress":
        return [["src.train_student", "compress", *common, *workers, *seed, *smoke_flag,
                 *flags(student=runs / "student" / "distilled" / "best.pt", out=runs / "student" / "pruned",
                        amount=comp.get("amount"), epochs=comp.get("epochs"), lr=comp.get("lr"),
                        weight_decay=comp.get("weight_decay"), batch_size=s.get("batch_size"),
                        strategy=cfg.get("augment"))]]
    if step == "export":
        return [["src.train_student", "export", *common, *workers, *seed, *smoke_flag,
                 *flags(model=runs / "student" / "pruned" / "best_model.pt", out=runs / "student" / "export",
                        calibration_images=cfg.get("export", {}).get("calibration_images"))]]
    if step == "evaluate":
        return [["src.evaluate", *common, *workers, *flags(runs=runs)]]
    if step == "xai":
        quick = dict(val_per_class=2, test_per_class=2, shap_background=8, shap_samples=10, sanity_images=1,
                     random_repeats=1) if smoke else {}
        settings = {k: xai.get(k) for k in ("val_per_class", "test_per_class", "per_session", "shap_background",
                                             "shap_samples", "sanity_images")}
        return [["src.evaluate_xai", *common, *seed,
                 *flags(masks=data.get("masks"), model=runs / "student" / "pruned" / "best_model.pt",
                        out=runs / "xai", **{**settings, **quick})]]
    if step == "collect":
        return [["src.collect_results", *flags(runs=runs, out=runs / "results_bundle.zip")]]
    raise ValueError(f"Unknown mode '{step}'. Choose from {STEPS + ['all']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    ap.add_argument("--mode", help="override the config's mode: " + ", ".join(STEPS + ["all"]))
    ap.add_argument("--runs", help="override runs_dir")
    ap.add_argument("--smoke", action="store_true", help="three batches per step; results in <runs>_smoke/")
    ap.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    ap.add_argument("--seed", type=int, help="train with this seed; results in <runs>/seed_<s>/")
    ap.add_argument("--all-seeds", action="store_true", help="every seed in the config's `seeds`, one after another")
    ap.add_argument("--force", action="store_true", help="seed mode: run steps whose result file already exists")
    ap.add_argument("--data", help="override the data path (model input, e.g. crops/ on the Colab VM)")
    ap.add_argument("--split-file", help="override the split file (e.g. a different specimen-level split)")
    ap.add_argument("--steps", help="seed mode: comma-separated steps instead of seed_runs.steps, e.g. "
                                    "teacher,baselines,scratch,evaluate")
    ap.add_argument("--baselines", help="comma-separated baseline architectures instead of the config's list")
    args = ap.parse_args()

    cfg = ConfigManager(args.config).config
    if args.data:
        cfg["data_details"]["path"] = args.data
    if args.split_file:
        cfg["data_details"]["split_file"] = args.split_file
    if args.baselines:
        cfg["baselines"] = args.baselines.split(",")
    mode = args.mode or cfg.get("mode", "all")
    runs = Path(args.runs or cfg.get("runs_dir", "runs"))
    if args.smoke:
        runs = runs.with_name(runs.name + "_smoke")
    seed_mode = args.all_seeds or args.seed is not None
    seed_cfg = cfg.get("seed_runs", {})
    primary = cfg.get("seed", 42)
    if args.all_seeds:
        seeds = cfg.get("seeds") or sys.exit("--all-seeds needs a `seeds` list in the config")
    else:
        seeds = [args.seed if args.seed is not None else None]
    if args.steps:
        steps = args.steps.split(",")
        unknown = [s for s in steps if s not in STEPS]
        if unknown:
            sys.exit(f"Unknown steps {unknown}. Choose from {STEPS}")
    elif mode == "all":
        steps = seed_cfg.get("steps", ALL) if seed_mode else ALL
    else:
        steps = [mode]

    for s in seeds:
        run_dir = runs / f"seed_{s}" if seed_mode else runs
        if seed_mode:
            print(f"\n##### seed {s}: {run_dir}", flush=True)
            if s == primary and seed_cfg.get("adopt_primary") and not args.dry_run:
                adopt_primary_run(runs, run_dir)
        for step in steps:
            if seed_mode and not args.force and step_done(step, cfg, run_dir):
                print(f"\n=== [{step}] already done in {run_dir} (--force to rerun)", flush=True)
                continue
            for cmd in commands(step, cfg, run_dir, args.smoke, seed_value=s, seed_mode=seed_mode):
                full = [sys.executable, "-m", *map(str, cmd)]
                print(f"\n=== [{step}] {' '.join(full[1:])}", flush=True)
                if args.dry_run:
                    continue
                result = subprocess.run(full, cwd=ROOT)
                if result.returncode != 0:
                    sys.exit(f"Step '{step}' failed (exit code {result.returncode}).")
    where = f"{runs}/seed_<s>/" if seed_mode else f"{runs}/"
    print(f"\nDone: {', '.join(steps)}. Results in {where}")


if __name__ == "__main__":
    main()
