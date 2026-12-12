"""Revision R1 GPU experiments: model variants, fills, shape-cue interventions, tables and the runner (CPU, tiny data)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]

torch = pytest.importorskip("torch")


# --------------------------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def tiny_data(tmp_path_factory):
    """8 crops per class with full-frame masks, a specimen-level split and a seed run with one untrained model."""
    from PIL import Image
    from src.model.architecture import MeatGuardS
    root = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(0)
    rows = []
    for cls, area in (("Fresh_CowMeat", 0.7), ("Spoiled_CowMeat", 0.25)):
        for i in range(8):
            (root / "crops" / cls).mkdir(parents=True, exist_ok=True)
            (root / "masks" / cls).mkdir(parents=True, exist_ok=True)
            img = rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)
            Image.fromarray(img).save(root / "crops" / cls / f"{cls[:1]}{i}.jpg")
            r = int(112 * np.sqrt(area / np.pi) * 2)
            yy, xx = np.mgrid[:224, :224]
            mask = ((yy - 112) ** 2 + (xx - 112) ** 2 < r ** 2).astype(np.uint8) * 255
            Image.fromarray(mask).save(root / "masks" / cls / f"{cls[:1]}{i}.png")
            split = ["train", "train", "train", "train", "val", "val", "test", "test"][i]
            rows.append({"path": f"{cls}/{cls[:1]}{i}.jpg", "class": cls, "session": i // 2 + (10 if cls[0] == "S" else 0),
                         "capture_session": i + (10 if cls[0] == "S" else 0), "split": split})
    spec = pd.DataFrame(rows)
    spec.to_csv(root / "specimens.csv", index=False)
    run = root / "runs" / "seed_42" / "student" / "scratch"
    run.mkdir(parents=True)
    torch.manual_seed(0)
    torch.save({"model_state_dict": MeatGuardS().state_dict(),
                "meta": {"class_names": ["Fresh_CowMeat", "Spoiled_CowMeat"]}}, run / "best.pt")
    from src.model.teacher import build_teacher
    mb = root / "runs" / "seed_42" / "baselines" / "mobilenet_v3_small"
    mb.mkdir(parents=True)
    torch.save({"model_state_dict": build_teacher("mobilenet_v3_small", pretrained=False).state_dict(),
                "meta": {"arch": "mobilenet_v3_small", "class_names": ["Fresh_CowMeat", "Spoiled_CowMeat"]}},
               mb / "best.pt")
    return root


# --------------------------------------------------------------------------------------------- models
@pytest.mark.parametrize("kw", [{"mixer": "ir"}, {"mixer": "identity"}, {"use_se": False}])
def test_meatguard_variants_build_and_load(tmp_path, kw):
    from src.model.architecture import MeatGuardS
    from src.train_student import load_student
    m = MeatGuardS(**kw)
    assert m(torch.randn(2, 3, 224, 224)).shape == (2, 2)
    torch.save({"model_state_dict": m.state_dict(), "meta": {"class_names": ["a", "b"], "variant": m.variant}},
               tmp_path / "best.pt")
    back = load_student(tmp_path / "best.pt")
    assert back.variant == m.variant


def test_default_meatguard_keeps_its_parameters():
    from src.model.architecture import MeatGuardS
    n = sum(p.numel() for p in MeatGuardS().parameters())
    assert n == 1137890                                       # 1.138 M, as in the paper
    ir = sum(p.numel() for p in MeatGuardS(mixer="ir").s3_attn.parameters())
    tr = sum(p.numel() for p in MeatGuardS().s3_attn.parameters())
    assert abs(ir - tr) / tr < 0.05                           # parameter-matched replacement


def test_pruning_report():
    from src.train_student import pruning_report
    r = pruning_report({"stage1.0": 32, "stage2.0.block.0": 128}, {"stage1.0": 16, "stage2.0.block.0": 128})
    assert r["stage"].tolist() == ["stage1", "stage2"] and r["removed_share"].tolist() == [0.5, 0.0]


# --------------------------------------------------------------------------------------------- fills
def test_fill_baselines():
    from src.xai.faithfulness import fill_baseline, perturbation_curve
    x = torch.randn(1, 3, 32, 32)
    assert torch.equal(fill_baseline(x, "mean"), torch.zeros_like(x))
    assert torch.equal(fill_baseline(x, "noise"), fill_baseline(x, "noise"))          # fixed seed
    assert fill_baseline(x, "blur").std() < x.std()
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 32 * 32, 2)).eval()
    t, f = perturbation_curve(model, x, np.random.rand(32, 32), 1, "deletion", fill="blur")
    assert len(t) == len(f) == 11
    with pytest.raises(ValueError):
        fill_baseline(x, "zeros")


def test_xai_stats_select_fill():
    from src.xai_stats import select_fill
    x = pd.DataFrame({"deletion_auc": [1.0], "insertion_auc": [1.0], "random_deletion_auc": [1.0],
                      "random_insertion_auc": [1.0], "deletion_auc_blur": [0.2], "insertion_auc_blur": [0.3],
                      "random_deletion_auc_blur": [0.4], "random_insertion_auc_blur": [0.5]})
    b = select_fill(x, "blur")
    assert b[["deletion_auc", "insertion_auc", "random_deletion_auc", "random_insertion_auc"]].iloc[0].tolist() == \
        [0.2, 0.3, 0.4, 0.5]
    with pytest.raises(ValueError):
        select_fill(x, "noise")


# --------------------------------------------------------------------------------------------- shape cue
def disk(r, size=224):
    yy, xx = np.mgrid[:size, :size]
    return (yy - size // 2) ** 2 + (xx - size // 2) ** 2 < r ** 2


def test_shape_cue_operations():
    from src import shape_cue_test as S
    img = np.full((224, 224, 3), 200, np.uint8)
    m = disk(50)
    x0, y0, side = S.square_window(m)
    assert side == 99 and m[y0:y0 + side, x0:x0 + side].any()
    sq = S.inscribed_square(m)
    assert sq is not None and m[sq[1]:sq[1] + sq[2], sq[0]:sq[0] + sq[2]].all()        # fully inside the mask
    assert 65 <= sq[2] <= 71                                                            # ~ 2 r / sqrt(2)
    small, area, scale = S.shrink(img, disk(100), 0.3)
    assert small.shape == (224, 224, 3) and abs(area - 0.3) < 0.02 and scale < 1
    assert S.shrink(img, disk(30), 0.3)[0] is None                                      # already small
    rng = np.random.default_rng(0)
    for kind in ("noise", "texture"):
        f = S.fill_background(img, m, kind, rng)
        assert (f[m] == 200).all() and not (f[~m] == 200).all()
    conds, meta = S.interventions(img, m, 1, 0.3, rng)
    assert {"spoiled_tight", "spoiled_inscribed", "spoiled_resample", "fill_noise", "fill_texture"} <= set(conds)
    conds, _ = S.interventions(img, disk(100), 0, 0.3, rng)
    assert "fresh_shrink" in conds and "spoiled_tight" not in conds


def test_shape_cue_summary_direction():
    from src.shape_cue_test import summarise
    paths = [f"S{i}" for i in range(10)] + [f"F{i}" for i in range(10)]
    labels = pd.Series([1] * 10 + [0] * 10, index=paths)
    groups = pd.Series([i // 2 for i in range(20)], index=paths)
    rows = []
    for seed in (0, 1):
        for p in paths:
            spoiled = p.startswith("S")
            rows.append((seed, "m", p, "original", 0.9 if spoiled else 0.1))
            if spoiled:
                rows.append((seed, "m", p, "spoiled_tight", 0.2))                     # recall collapses
            else:
                rows.append((seed, "m", p, "fresh_shrink", 0.1))                       # no change
    df = pd.DataFrame(rows, columns=["seed", "model", "path", "condition", "p_spoiled"])
    s, per_seed = summarise(df, labels, groups, np.random.default_rng(0), n_boot=200)
    t = s.set_index("condition")
    assert t.loc["spoiled_tight", "delta_rate"] == -1.0 and t.loc["spoiled_tight", "rate_before"] == 1.0
    assert t.loc["fresh_shrink", "delta_rate"] == 0.0 and t.loc["spoiled_tight", "seeds_rate_down"] == 2
    assert len(per_seed) == 4


def test_shape_cue_end_to_end(tiny_data, tmp_path):
    from src import shape_cue_test as S
    s = S.main(["--data", str(tiny_data / "crops"), "--split-file", str(tiny_data / "specimens.csv"),
                "--runs", str(tiny_data / "runs"), "--seeds", "42", "--n-boot", "50", "--out", str(tmp_path),
                "--device", "cpu"])
    assert set(s["model"]) == {"meatguard_s:scratch", "baseline:mobilenet_v3_small"}
    assert (tmp_path / "shape_cue_dumbbell.pdf").exists() and (tmp_path / "shape_cue_examples.png").exists()
    info = json.loads((tmp_path / "summary.json").read_text())
    assert info["applied"]["fresh_shrink"] == 2 and info["applied"]["spoiled_inscribed"] == 2


# --------------------------------------------------------------------------------------------- XAI on a baseline
def test_evaluate_xai_mobilenet_with_fills(tiny_data, tmp_path):
    out = tmp_path / "xai"
    r = subprocess.run([sys.executable, "-m", "src.evaluate_xai", "--data", str(tiny_data / "crops"),
                        "--split-file", str(tiny_data / "specimens.csv"), "--device", "cpu",
                        "--model", str(tiny_data / "runs/seed_42/baselines/mobilenet_v3_small/best.pt"),
                        "--out", str(out), "--fills", "mean", "blur", "noise", "--sanity-methods", "gradcam", "shap",
                        "--val-per-class", "1", "--test-per-class", "1", "--shap-background", "2",
                        "--shap-samples", "2", "--sanity-images", "1", "--random-repeats", "1"],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    df = pd.read_csv(out / "xai_per_image.csv")
    for c in ("deletion_auc_blur", "insertion_auc_noise", "random_deletion_auc_noise"):
        assert c in df.columns
    summ = json.loads((out / "xai_summary.json").read_text())
    assert summ["gradcam_layer"].startswith("body.features.") and summ["fills"] == ["mean", "blur", "noise"]
    sanity = pd.read_csv(out / "sanity_check.csv")
    assert set(sanity["method"]) == {"gradcam", "shap"} and "body.features.0" in set(sanity["randomised_up_to"])


# --------------------------------------------------------------------------------------------- tables
def test_random_split_table_matches_leakage_diagnostics():
    from src.leakage_table import random_split
    from src.r1_tables import random_split_table
    from src.train_teacher import check_split
    spec = pd.DataFrame({"path": [f"{c}/{i}.jpg" for c in ("A", "B") for i in range(50)],
                         "class": ["A"] * 50 + ["B"] * 50, "session": np.arange(100) // 10,
                         "capture_session": np.arange(100) // 5, "split": "train"})
    tab = random_split_table(spec)
    ref = random_split(spec["path"].tolist())
    assert (tab.set_index("path")["split"] == ref).all()
    assert tab["split"].value_counts().to_dict() == {"train": 70, "val": 15, "test": 15}
    tmp = Path(pytest.importorskip("tempfile").mkdtemp()) / "r.csv"
    tab.to_csv(tmp, index=False)
    check_split(tmp)                                          # one id per image: passes the session check


def test_split_f1_and_ablation_tables(tmp_path):
    from src import r1_tables as T
    def results(path, models):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"models": {n: {"macro_f1": f, "accuracy": f, "recall_positive": f, "roc_auc": f,
                                                   "macro_f1_ci95_sessions": [f - .05, f + .05], "params_m": 1.0,
                                                   "gmacs": 0.3, "cpu_latency_ms": 10 + 10 * f}
                                               for n, f in models.items()}}))
        return path
    r = results(tmp_path / "r.json", {"teacher:resnet50": 0.99, "meatguard_s:scratch": 0.97})
    s = results(tmp_path / "s.json", {"teacher:convnext_tiny": 0.95, "meatguard_s:scratch": 0.90})
    f1 = T.split_f1_table({"random": r, "session": s, "specimen": tmp_path / "missing.json"})
    assert set(f1["split"]) == {"random", "session"} and set(f1["model"]) == {"teacher", "meatguard_s:scratch"}
    T.split_figure(f1, None, tmp_path / "fig")
    for seed, f in ((42, 0.80), (0, 0.84), (1, 0.82)):
        results(tmp_path / "runs" / f"seed_{seed}" / "results_r1" / "test_results.json",
                {"meatguard_s:ablation_ir": f, "baseline:mobilevit_xxs": f + 0.05})
        results(tmp_path / "runs" / f"seed_{seed}" / "results" / "test_results.json", {"meatguard_s:scratch": f + 0.02})
    tab = T.cmd_ablations(type("A", (), {"runs": tmp_path / "runs", "out": tmp_path / "abl", "cost": "cpu_latency_ms",
                                         "no_figure": False})())
    row = tab.set_index("model").loc["meatguard_s:ablation_ir"]
    assert row["n_seeds"] == 3 and abs(row["macro_f1_mean"] - 0.82) < 1e-9 and abs(row["macro_f1_sd"] - 0.02) < 1e-9
    assert (tmp_path / "abl" / "accuracy_cost.pdf").exists()


def test_pareto():
    from src.r1_tables import pareto
    pts = [(1, 0.80), (2, 0.85), (3, 0.83), (4, 0.90)]
    assert sorted(pareto(pts)) == [0, 1, 3]


def test_split_sweep_row(tmp_path):
    from src.r1_tables import sweep_row
    rep = tmp_path / "groups_report.json"
    rep.write_text(json.dumps({"settings": {"min_inliers": 15, "min_cos": 0.7}, "n_groups": 300, "largest_group": 90,
                               "groups_spanning_sessions": 40,
                               "counts": {"Fresh": {"train": 70, "val": 15, "test": 15}, "Spoiled": {"train": 7, "val": 2, "test": 1}},
                               "residual_leakage": {"test|same_class": {"n": 16, "inliers>=15": 2, "inliers>=20": 0}}}))
    row = sweep_row("x", rep, None)
    assert row["n_train"] == 77 and row["test_residual_ge15"] == 0.125 and row["min_inliers"] == 15


def test_compression_tables(tmp_path):
    from src.compression_table import channel_table, steps_table, sweep_table
    run = tmp_path
    (run / "student" / "distilled").mkdir(parents=True)
    (run / "student" / "pruned").mkdir(parents=True)
    (run / "student" / "export").mkdir(parents=True)
    (run / "results").mkdir()
    val = lambda f: {"macro_f1": f, "recall_positive": f}
    (run / "student/distilled/summary.json").write_text(json.dumps({"params_m": 1.14, "gmacs": 0.36, "val": val(0.87)}))
    (run / "student/pruned/summary.json").write_text(json.dumps(
        {"cost_after": {"params_m": 0.85, "gmacs": 0.24}, "val": val(0.867), "val_after_pruning_before_finetune": val(0.32),
         "config": {"amount": 0.3}, "channels_before": {"stage1.0": 32, "stage2.0.block.0": 128},
         "channels_after": {"stage1.0": 16, "stage2.0.block.0": 88}}))
    (run / "student/export/summary.json").write_text(json.dumps({"size_mb": {"tflite_int8": 0.953}, "val_int8": val(0.79)}))
    (run / "results/test_results.json").write_text(json.dumps({"models": {
        "meatguard_s:distilled": {"macro_f1": 0.85, "recall_positive": 0.8, "accuracy": 0.85, "file_size_mb": 4.4},
        "meatguard_s:pruned": {"macro_f1": 0.84, "recall_positive": 0.8, "accuracy": 0.84, "file_size_mb": 3.3},
        "meatguard_s:int8": {"macro_f1": 0.78, "recall_positive": 0.6, "accuracy": 0.79, "file_size_mb": 0.953},
        "meatguard_s:deployed": {"macro_f1": 0.83, "recall_positive": 0.8, "accuracy": 0.83, "file_size_mb": 0.955}}}))
    qv = run / "student/export/quant_variants"
    qv.mkdir()
    pd.DataFrame({"variant": ["int8_full", "int8_ln"], "size_mb": [0.953, 0.955], "macro_f1": [0.79, 0.86],
                  "recall_positive": [0.6, 0.85]}).to_csv(qv / "summary.csv", index=False)
    t = steps_table(run, {"macro_f1": 0.3, "recall_positive": 0.1, "accuracy": 0.5}).set_index("step")
    assert t.loc["pruned_before_ft", "val_macro_f1"] == 0.32 and t.loc["pruned_before_ft", "test_macro_f1"] == 0.3
    assert t.loc["deployed", "val_macro_f1"] == 0.86 and t.loc["int8", "gflops"] == 0.48
    _, stages = channel_table(run)
    assert stages.set_index("stage").loc["stage1", "removed_share"] == 0.5
    assert sweep_table(run).empty


# --------------------------------------------------------------------------------------------- matching validation
def test_matching_summaries():
    from src.data.match_validation import summarise_recall, summarise_ungated, synthetic_view
    pairs = pd.DataFrame({"query": ["a", "a", "b", "b"], "inliers": [40, 25, 22, 3], "in_gate": [True, False, False, False],
                          "same_group": [True, True, False, False], "query_split": ["test", "test", "train", "train"],
                          "match_split": ["train", "test", "val", "train"]})
    s = summarise_ungated(pairs)
    assert s["ge20"]["matches"] == 3 and s["ge20"]["outside_gate"] == 2
    assert s["ge20"]["outside_gate_other_group"] == 1 and s["ge20"]["other_group_train_vs_heldout"] == 1
    from PIL import Image
    img, p = synthetic_view(Image.new("RGB", (224, 224), (200, 50, 50)), np.random.default_rng(0))
    assert 0.5 <= p["scale"] <= 1 and img.size[0] <= 224
    rec = pd.DataFrame({"inliers": [30, 10], "scale": [0.6, 0.9], "crop": [0.7, 0.8], "rotation": [20, 2], "flip": [1, 0]})
    assert summarise_recall(rec)["recall_ge20"] == 0.5


# --------------------------------------------------------------------------------------------- runners
def run_module(*args):
    r = subprocess.run([sys.executable, "-m", *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    return r.stdout


def test_main_steps_and_baselines_override(tmp_path):
    out = run_module("src.main", "--config", ROOT / "configs/config_r1.yaml", "--runs", tmp_path, "--seed", 42,
                     "--steps", "baselines,scratch", "--baselines", "mobilevit_xxs", "--dry-run")
    assert "--arch mobilevit_xxs" in out and "src.train_student distill" in out and "--arch efficientnet_b0" not in out
    assert "src.evaluate " not in out


@pytest.mark.parametrize("task", ["ablations", "hybrids", "prune-sweep", "random-split", "xai", "shape-cue",
                                  "evaluate-extra", "split-sweep", "smoke", "tables"])
def test_r1_gpu_dry_run(tmp_path, task):
    out = run_module("src.r1_gpu", task, "--data", "crops", "--runs", tmp_path / "runs_specimen",
                     "--sessions", "sessions.csv", "--random-runs", tmp_path / "runs_random",
                     "--smoke-dir", tmp_path / "smoke", "--dry-run")
    if task == "ablations":
        assert out.count("--run-name ablation_") == 9 and "--mixer ir" in out and "--no-se" in out and "--no-kd" in out
    if task == "hybrids":
        assert out.count("--baselines mobilevit_xxs,edgenext_xx_small") == 5
    if task == "prune-sweep":
        assert all(f"--amount {a}" in out for a in (0.1, 0.2, 0.3, 0.4, 0.5)) and "--eval-before-ft" in out
    if task == "random-split":
        assert "--steps teacher,baselines,scratch,evaluate" in out and "random_split.csv" in out
    if task == "split-sweep":
        assert out.count("src.data.specimen_groups") == 4 and "--min-cos 0.6" in out
    assert not (tmp_path / "runs_specimen").exists()          # a dry run writes nothing
