"""Runner for the revision (R1) GPU experiments. One subcommand per experiment; every step that has written its
result file is skipped, and training steps resume from their last epoch, so a subcommand can be re-run after a
Colab disconnect. Settings: the `r1_gpu` block of configs/config_r1.yaml.

  smoke          every code path below on a few batches / images, results in --smoke-dir (check before the long runs)
  shape-cue      shape-cue intervention test on the trained models of every seed (comment 8)        minutes
  xai            explanations with mean / blur / noise fills, MeatGuard-S (pruned) and MobileNetV3-Small, SHAP in the
                 randomisation check; clustered statistics per fill; Figure 5(e) (comment 8)        ~1-2 h
  prune-sweep    pruning ratios 0.1-0.5 with fine-tuning on the primary run; compression-step table (comment 7)  ~1 h
  random-split   random image-level split: write it, train teacher (ResNet-50), baselines and MeatGuard-S (no KD),
                 evaluate; then the leakage table with macro-F1 and the split figure (comment 4)    ~4 h
  hybrids        MobileViT-XXS and EdgeNeXt-XXS (pretrained, timm) for every seed; TFLite export check (comment 6)  ~3 h
  ablations      MeatGuard-S architecture ablations without KD for the ablation seeds (comment 6)   ~1-2 h per run
  evaluate-extra test evaluation of the hybrids and ablations per seed, into seed_<s>/results_r1/; ablation table and
                 accuracy-against-cost figure
  split-sweep    specimen-level split rebuilt for each matching setting; MobileNetV3-Small and MeatGuard-S (no KD)
                 retrained on each; sensitivity table (comment 3)                                    ~1.5 h per setting
  ungated        matching validation without the candidate gate (CPU, images; comment 3)            ~0.5 h
  recall         matching recall on synthetic re-photographs (images, DINOv2; comment 3)            minutes
  tables         rebuild every table and figure from the result files (CPU)

Usage (from the repository root; on Colab see notebooks/06_r1_gpu_experiments.ipynb):
    python -m src.r1_gpu shape-cue --data <crops> --runs runs_specimen --check runs/specimen_check
    python -m src.r1_gpu hybrids --data <crops> --dry-run
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.main import commands as main_commands, flags  # noqa: E402
from src.utils.config_manager import ConfigManager  # noqa: E402


class Runner:
    def __init__(self, args):
        self.args = args
        cfg = ConfigManager(args.config).config
        cfg["data_details"]["path"] = args.data
        cfg["data_details"]["split_file"] = args.specimens
        if args.masks:
            cfg["data_details"]["masks"] = args.masks
        self.cfg = cfg
        self.r1 = cfg.get("r1_gpu", {})
        self.runs = Path(args.runs)                       # primary run; seed_<s>/ inside
        self.check = Path(args.check)                     # specimens.csv, embeddings.npz, edges.csv, neighbours.csv
        self.out = self.runs / "R1"

    # ---------------------------------------------------------------------------------------- helpers
    def run(self, module_args, done=None, label=None):
        """python -m <module_args>, unless `done` exists. Returns True if it ran (or would run, in a dry run)."""
        if done is not None and Path(done).exists() and not self.args.force:
            print(f"--- [{label or module_args[0]}] done: {done}", flush=True)
            return False
        cmd = [sys.executable, "-m", *map(str, module_args)]
        print(f"\n=== {' '.join(cmd[2:])}", flush=True)
        if self.args.dry_run:
            return True
        r = subprocess.run(cmd, cwd=ROOT)
        if r.returncode != 0:
            sys.exit(f"Failed (exit code {r.returncode}): {' '.join(cmd[2:])}")
        return True

    def main_py(self, runs, seed, steps, split_file=None, baselines=None):
        """src.main in seed mode for the given steps (it skips the steps already done itself)."""
        args = ["src.main", "--config", self.args.config, "--runs", runs, "--seed", seed, "--steps", ",".join(steps),
                "--data", self.args.data, "--split-file", split_file or self.args.specimens]
        if baselines:
            args += ["--baselines", ",".join(baselines)]
        return self.run(args, label=f"main {','.join(steps)} seed {seed}")

    def common(self, split_file=None):
        return flags(data=self.args.data, split_file=split_file or self.args.specimens,
                     num_workers=self.cfg.get("num_workers", 4))

    def seeds_available(self):
        return sorted(int(d.name.split("_")[1]) for d in self.runs.glob("seed_*")
                      if d.name.split("_")[1].lstrip("-").isdigit() and (d / "results" / "test_results.json").exists())

    # ---------------------------------------------------------------------------------------- experiments
    def shape_cue(self):
        seeds = self.args.seeds or self.seeds_available() or [42]
        self.run(["src.shape_cue_test", "--data", self.args.data, *flags(masks=self.args.masks),
                  "--split-file", self.args.specimens, "--runs", self.runs, "--seeds", *seeds,
                  "--out", self.out / "shape_cue"], done=self.out / "shape_cue" / "summary.json")

    def xai(self):
        x, r1 = self.cfg.get("xai", {}), self.r1
        fills = r1.get("xai_fills", ["mean", "blur", "noise"])
        for name, rel in r1.get("xai_models", {}).items():
            model = self.runs / rel
            out = self.out / "xai_fills" / name
            if not model.exists() and not self.args.dry_run:
                print(f"--- [xai] {name}: {model} not found, skipped")
                continue
            self.run(["src.evaluate_xai", "--data", self.args.data, *flags(masks=self.args.masks),
                      "--split-file", self.args.specimens, "--model", model, "--out", out, "--fills", *fills,
                      "--sanity-methods", "gradcam", "occlusion", "shap",
                      *flags(test_per_class=r1.get("xai_test_per_class", 300), val_per_class=x.get("val_per_class"),
                             per_session=x.get("per_session"), shap_background=x.get("shap_background"),
                             shap_samples=x.get("shap_samples"), sanity_images=x.get("sanity_images"),
                             seed=self.cfg.get("seed", 42))],
                     done=out / "xai_summary.json", label=f"xai {name}")
            for fill in fills:
                self.run(["src.xai_stats", "--xai", out / "xai_per_image.csv", "--fill", fill,
                          "--out", out / f"stats_{fill}", *(["--mixed"] if fill == "mean" else [])],
                         done=out / f"stats_{fill}" / "summary.json", label=f"xai_stats {name} {fill}")
            self.run(["src.r1_tables", "xai-fills", "--out", out,
                      "--stats", *[f"{f}={out / f'stats_{f}'}" for f in fills]], label=f"xai-fills {name}")

    def prune_sweep(self):
        comp, s = self.cfg.get("compression", {}), self.cfg.get("training", {})
        student = self.runs / "student"
        for a in self.r1.get("prune_amounts", [0.1, 0.2, 0.3, 0.4, 0.5]):
            out = student / "prune_sweep" / f"amount_{a}"
            self.run(["src.train_student", "compress", *self.common(), *flags(seed=self.cfg.get("seed", 42)),
                      "--student", student / "distilled" / "best.pt", "--out", out, "--amount", a,
                      *flags(epochs=comp.get("epochs"), lr=comp.get("lr"), weight_decay=comp.get("weight_decay"),
                             batch_size=s.get("batch_size"), strategy=self.cfg.get("augment"))],
                     done=out / "summary.json", label=f"prune {a}")
        self.run(["src.compression_table", "--run", self.runs, "--out", self.out / "compression", "--eval-before-ft",
                  "--data", self.args.data, "--split-file", self.args.specimens],
                 done=self.out / "compression" / "pruned_before_ft_test.json", label="compression table")
        self.run(["src.compression_table", "--run", self.runs, "--out", self.out / "compression"], label="compression table")

    def random_split(self):
        split = self.out / "random_split" / "random_split.csv"
        self.run(["src.r1_tables", "random-split", "--specimens", self.args.specimens, "--out", split], done=split)
        runs = Path(self.args.random_runs)
        self.main_py(runs, 42, ["teacher", "baselines", "scratch", "evaluate"], split_file=split)
        self.split_tables()

    def split_tables(self):
        self.run(["src.leakage_table", "--check", self.check, "--out", self.out / "leakage"], label="leakage diagnostics")
        self.run(["src.r1_tables", "split-f1", "--random", Path(self.args.random_runs) / "seed_42" / "results" / "test_results.json",
                  "--session", Path(self.args.session_runs) / "results" / "test_results.json",
                  "--specimen", self.runs / "seed_42" / "results" / "test_results.json",
                  "--leakage", self.out / "leakage" / "leakage_table.csv", "--out", self.out / "leakage"], label="split-f1")
        if (self.out / "leakage" / "split_f1.csv").exists() or self.args.dry_run:
            self.run(["src.leakage_table", "--check", self.check, "--out", self.out / "leakage",
                      "--f1", self.out / "leakage" / "split_f1.csv"], label="leakage table + F1")

    def hybrids(self):
        archs = self.r1.get("hybrid_archs", ["mobilevit_xxs", "edgenext_xx_small"])
        for seed in self.args.seeds or self.r1.get("hybrid_seeds", self.cfg.get("seeds", [42])):
            self.main_py(self.runs, seed, ["baselines"], baselines=archs)
        self.export_check(archs)

    def export_check(self, archs):
        """Can each hybrid be converted to a full-integer TFLite model like MeatGuard-S? (seed 42)"""
        path = self.out / "ablations" / "export_check.json"
        if path.exists() and not self.args.force:
            print(f"--- [export check] done: {path}")
            return
        print("\n=== TFLite INT8 export check of the hybrids (seed 42)")
        if self.args.dry_run:
            return
        from src.data.dataset import make_loaders
        from src.model.teacher import load_teacher
        from src.utils.export import export_tflite_int8
        result = {}
        calib, _, _, _ = make_loaders(self.args.data, strategy="baseline", batch_size=32,
                                      split_file=self.args.specimens, num_workers=2)
        for arch in archs:
            ckpt = self.runs / "seed_42" / "baselines" / arch / "best.pt"
            if not ckpt.exists():
                result[arch] = {"ok": False, "error": f"{ckpt} not found"}
                continue
            try:
                model = load_teacher(ckpt)[0]
                paths = export_tflite_int8(model, calib, str(self.out / "ablations" / "export" / arch), name=arch,
                                           max_calibration=200)
                result[arch] = {"ok": True, "tflite_int8_mb": round(Path(paths["tflite_int8"]).stat().st_size / 2 ** 20, 3)}
            except Exception as e:                       # report, do not stop the runner
                result[arch] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:500]}"}
            print(arch, result[arch])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2))

    def ablations(self):
        s = self.cfg.get("training", {})
        for seed in self.args.seeds or self.r1.get("ablation_seeds", [42, 0, 1]):
            seed_dir = self.runs / f"seed_{seed}"
            for name, opts in self.r1.get("ablations", {}).items():
                cmd = main_commands("scratch", self.cfg, seed_dir, False, seed_value=seed, seed_mode=True)[0]
                cmd += flags(run_name=name, mixer=opts.get("mixer"), no_se=opts.get("no_se", False))
                self.run(cmd, done=seed_dir / "student" / name / "summary.json", label=f"{name} seed {seed}")

    def evaluate_extra(self):
        patterns = [f"baseline:{a}" for a in self.r1.get("hybrid_archs", [])] + \
                   [f"meatguard_s:{n}" for n in self.r1.get("ablations", {})]
        from src.evaluate import find_models
        import fnmatch
        for d in sorted(self.runs.glob("seed_*")):
            present = [n for n in find_models(d) if any(fnmatch.fnmatch(n, p) for p in patterns)]
            res = d / "results_r1" / "test_results.json"
            have = set(json.loads(res.read_text())["models"]) if res.exists() else set()
            if not present or (set(present) <= have and not self.args.force):
                print(f"--- [evaluate-extra] {d.name}: " + ("nothing to evaluate" if not present else "done"))
                continue
            self.run(["src.evaluate", *self.common(), "--runs", d, "--out", d / "results_r1", "--include", *present],
                     label=f"evaluate-extra {d.name}")
        self.run(["src.r1_tables", "ablations", "--runs", self.runs, "--out", self.out / "ablations"], label="ablation table")

    def split_sweep(self):
        if not self.args.sessions:
            sys.exit("split-sweep needs --sessions (the capture-session split, sessions.csv)")
        base_edges = self.check / "edges.csv"
        for name, (inl, cos) in self.r1.get("split_sweep", {}).items():
            d = self.out / "split_sweep" / name
            spec = d / "specimens.csv"
            if not (spec.exists() and (d / "groups_report.json").exists()) or self.args.force:
                if not self.args.dry_run:
                    d.mkdir(parents=True, exist_ok=True)
                    known = [f for f in (base_edges, d / "edges.csv", d / "edges_previous.csv") if f.exists()]
                    merged = pd.concat([pd.read_csv(f) for f in known]).drop_duplicates(["a", "b"])
                    merged.to_csv(d / "edges.csv", index=False)  # renamed to edges_previous.csv and reused by --resume
                self.run(["src.data.specimen_groups", "--data", self.args.data, "--split-file", self.args.sessions,
                          "--embeddings", self.check / "embeddings.npz", "--out", spec, "--min-inliers", inl,
                          "--min-cos", cos, "--resume", "--cache", 4000], label=f"regroup {name}")
            self.main_py(d / "runs", 42, ["baselines", "scratch", "evaluate"], split_file=spec,
                         baselines=self.r1.get("split_sweep_baselines", ["mobilenet_v3_small"]))
        self.run(["src.r1_tables", "split-sweep", "--sweep", self.out / "split_sweep",
                  "--default-report", self.check / "groups_report.json",
                  "--default-results", self.runs / "seed_42" / "results" / "test_results.json",
                  "--out", self.out / "split_sweep" / "split_sensitivity.csv"], label="split sensitivity table")

    def ungated(self):
        self.run(["src.data.match_validation", "ungated", "--data", self.args.data, "--check", self.check,
                  "--out", self.out / "match_validation"], done=self.out / "match_validation" / "ungated_summary.json")

    def recall(self):
        self.run(["src.data.match_validation", "recall", "--data", self.args.data, "--check", self.check, "--gate",
                  "--out", self.out / "match_validation"], done=self.out / "match_validation" / "recall_summary.json")

    def tables(self):
        self.split_tables()
        self.run(["src.compression_table", "--run", self.runs, "--out", self.out / "compression"], label="compression")
        self.run(["src.r1_tables", "ablations", "--runs", self.runs, "--out", self.out / "ablations"], label="ablations")
        if (self.out / "split_sweep").exists():
            self.run(["src.r1_tables", "split-sweep", "--sweep", self.out / "split_sweep",
                      "--default-report", self.check / "groups_report.json",
                      "--default-results", self.runs / "seed_42" / "results" / "test_results.json",
                      "--out", self.out / "split_sweep" / "split_sensitivity.csv"], label="split sensitivity")

    # ---------------------------------------------------------------------------------------- smoke test
    def smoke(self):
        """Each new code path on a few batches or images, written to --smoke-dir (never into the results)."""
        sd = Path(self.args.smoke_dir)
        if sd.exists() and not self.args.dry_run:
            shutil.rmtree(sd)
        c = self.common()
        self.run(["src.train_student", "distill", *c, "--out", sd / "student", "--no-kd", "--mixer", "ir",
                  "--run-name", "ablation_ir", "--epochs", 1, "--smoke"])
        self.run(["src.train_student", "distill", *c, "--out", sd / "student", "--no-kd", "--no-se",
                  "--run-name", "ablation_no_se", "--epochs", 1, "--smoke"])
        for arch in self.r1.get("hybrid_archs", []):
            self.run(["src.train_teacher", "train", "--arch", arch, *c, "--out", sd / "baselines", "--epochs", 1,
                      "--smoke", "--allow-partial"])
        distilled = self.runs / "student" / "distilled" / "best.pt"
        self.run(["src.train_student", "compress", *c, "--student", distilled, "--out", sd / "prune", "--amount", 0.2,
                  "--epochs", 1, "--smoke"])
        self.run(["src.evaluate", *c, "--runs", sd, "--out", sd / "results_r1", "--no-latency",
                  "--include", "meatguard_s:ablation_*", "baseline:*"])
        for name, rel in self.r1.get("xai_models", {}).items():
            self.run(["src.evaluate_xai", "--data", self.args.data, *flags(masks=self.args.masks),
                      "--split-file", self.args.specimens, "--model", self.runs / rel, "--out", sd / "xai" / name,
                      "--fills", "mean", "blur", "noise", "--sanity-methods", "gradcam", "occlusion", "shap",
                      "--val-per-class", 2, "--test-per-class", 2, "--shap-background", 8, "--shap-samples", 10,
                      "--sanity-images", 1, "--random-repeats", 1])
            self.run(["src.xai_stats", "--xai", sd / "xai" / name / "xai_per_image.csv", "--fill", "blur",
                      "--n-boot", 200, "--out", sd / "xai" / name / "stats_blur"])
        self.run(["src.shape_cue_test", "--data", self.args.data, *flags(masks=self.args.masks),
                  "--split-file", self.args.specimens, "--runs", self.runs, "--seeds", 42, "--limit", 6,
                  "--n-boot", 200, "--out", sd / "shape_cue"])
        self.run(["src.r1_tables", "random-split", "--specimens", self.args.specimens, "--out", sd / "random_split.csv"])
        self.run(["src.data.match_validation", "ungated", "--data", self.args.data, "--check", self.check,
                  "--out", sd / "match_validation", "--queries", 2, "--top", 3])
        self.run(["src.data.match_validation", "recall", "--data", self.args.data, "--check", self.check,
                  "--out", sd / "match_validation", "--n", 4])
        print(f"\nSmoke test passed; outputs in {sd}")


TASKS = {"smoke": "smoke", "shape-cue": "shape_cue", "xai": "xai", "prune-sweep": "prune_sweep",
         "random-split": "random_split", "hybrids": "hybrids", "ablations": "ablations",
         "evaluate-extra": "evaluate_extra", "split-sweep": "split_sweep", "ungated": "ungated", "recall": "recall",
         "tables": "tables"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=list(TASKS))
    ap.add_argument("--config", default=str(ROOT / "configs" / "config_r1.yaml"))
    ap.add_argument("--data", required=True, help="crops/ ImageFolder root")
    ap.add_argument("--masks", default=None, help="masks/ root (default: <data>/../masks)")
    ap.add_argument("--specimens", default="runs/specimen_check/specimens.csv", help="the specimen-level split")
    ap.add_argument("--sessions", default=None, help="capture-session split sessions.csv (split-sweep only)")
    ap.add_argument("--check", default="runs/specimen_check", help="outputs of specimen_check / specimen_groups")
    ap.add_argument("--runs", default="runs_specimen", help="primary run with seed_<s>/ inside")
    ap.add_argument("--session-runs", default="runs", help="the run on the capture-session split (results/)")
    ap.add_argument("--random-runs", default="runs_random", help="where the random-split models go")
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="override the seeds of the task")
    ap.add_argument("--smoke-dir", default="/content/r1_smoke" if Path("/content").exists() else "runs_r1_smoke")
    ap.add_argument("--force", action="store_true", help="re-run steps whose result file exists")
    ap.add_argument("--dry-run", action="store_true", help="print the commands only")
    args = ap.parse_args(argv)
    getattr(Runner(args), TASKS[args.task])()


if __name__ == "__main__":
    main()
