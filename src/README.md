# MeatGuard II — Source Code (`src/`)

Core Python package: data protocol (capture sessions, specimen groups, meat segmentation), MeatGuard-S and its
teachers, distillation and compression, explainability, evaluation, specimen-clustered statistics and paper figures.
Run everything from the repository root as modules (`python -m src.<name>`). The order of the steps is in
[`RUNBOOK.md`](../RUNBOOK.md).

## Pipeline scripts

| Script | Commands | Writes |
|---|---|---|
| [`data/sessions.py`](data/sessions.py) | capture sessions (dHash + union-find) and the session-level split | `sessions.csv` |
| [`data/segment_meat.py`](data/segment_meat.py) | Grounding DINO + SAM 2.1 meat masks and crops (resumable) | `masks/`, `masked/`, `crops/`, `segmentation.csv` |
| [`data/specimen_check.py`](data/specimen_check.py) | DINOv2 embeddings; how often the same piece of meat crosses the session split | `runs/specimen_check/` (`embeddings.npz`, `neighbours.csv`, `summary.json`) |
| [`data/specimen_groups.py`](data/specimen_groups.py) | specimen groups (DINOv2 candidates, AKAZE + RANSAC verification) and the specimen-level split; residual check | `specimens.csv`, `edges.csv`, `groups_report.json` |
| [`data/match_validation.py`](data/match_validation.py) | `distributions`, `ungated`, `recall`: validation of the specimen matching | `R1/match_validation/` |
| [`train_teacher.py`](train_teacher.py) | `train --arch <name>` (teachers and baselines), `select` | `teacher/<arch>/`, `teacher_selection.json`; `baselines/<arch>/` |
| [`train_student.py`](train_student.py) | `distill` (`--no-kd` for the ablation; `--mixer`, `--no-se` for the architecture ablations), `compress`, `export` | `student/{distilled,scratch,pruned,export}/` |
| [`quantize_variants.py`](quantize_variants.py) | per-layer quantisation error; INT8 variants with selected layers in float (the deployed model) | `student/export/quant_variants/` |
| [`evaluate.py`](evaluate.py) | test evaluation of every trained model (`--include` for extra models) | `results/test_results.{json,csv}`, `predictions.csv` |
| [`evaluate_xai.py`](evaluate_xai.py) | Grad-CAM layer selection (validation), faithfulness with several fills, meat share, randomisation check | `xai/` |
| [`main.py`](main.py) | config-driven runner: `--mode <step>\|all`, `--config`, `--seed`, `--all-seeds`, `--smoke`, `--dry-run`; used by the `Makefile` | |
| [`collect_results.py`](collect_results.py) | zip all result files (no weights) | `results_bundle.zip` |

### Revision analyses (five seeds and reviewer comments)

| Script | Purpose | Writes |
|---|---|---|
| [`aggregate_seeds.py`](aggregate_seeds.py) | Tables 5 and 6 over seeds, paired tests per seed, variance decomposition, seed-spread figure | `R1/seeds/` |
| [`r1_gpu.py`](r1_gpu.py) | runner for the GPU experiments, one subcommand each (`shape-cue`, `xai`, `prune-sweep`, `random-split`, `hybrids`, `ablations`, `evaluate-extra`, `split-sweep`, `ungated`, `recall`, `tables`) | see RUNBOOK section 7 |
| [`r1_tables.py`](r1_tables.py) | tables and figures of the GPU experiments from the result files; the random image-level split | `R1/` |
| [`leakage_table.py`](leakage_table.py) | leakage diagnostics under the random, capture-session and specimen-level splits | `R1/leakage/` |
| [`residual_list.py`](residual_list.py), [`residual_impact.py`](residual_impact.py) | residual weak train matches of held-out images, and the test metrics without them | `R1/residual_matches/` |
| [`shape_cue_test.py`](shape_cue_test.py) | interventions on the extent of the meat and the background fill | `R1/shape_cue/` |
| [`mask_area_seeds.py`](mask_area_seeds.py) | spoiled-class recall by mask-area quartile and Spearman correlation, per seed | `R1/mask_area/` |
| [`xai_stats.py`](xai_stats.py) | specimen-clustered intervals and tests for the explanation measures | `R1/xai_stats/` |
| [`xai_examples.py`](xai_examples.py) | example explanations of fresh and spoiled test images | figure files |
| [`compression_table.py`](compression_table.py) | size and accuracy after each compression step; pruning sweep | `R1/compression/` |
| [`reviewer_analyses.py`](reviewer_analyses.py) | additional analyses of the pre-submission review | |
| [`app_parity.py`](app_parity.py) | `prepare` / `compare`: the Android app against the Python pipeline on the test images | parity reports |

Every training command saves `best` and `last` checkpoints, `history.csv` (one row per epoch) and `summary.json`
(configuration, parameters and MACs, best validation metrics, split-file SHA-256, GPU and package versions), and
resumes from `last.pt` when re-run. `--smoke` runs three batches per epoch to check the setup. Model selection uses
validation macro-F1 only; the test split is read by `train_teacher select` (selected teacher only) and `evaluate.py`.

## Packages

| Module | Contents |
|---|---|
| [`data/`](data/) | `sessions.py` (dHash session linking, union-find, stratified group split), `specimen_check.py` (DINOv2 retrieval, `Verifier`: AKAZE + RANSAC), `specimen_groups.py`, `match_validation.py`, `segment_meat.py` (meat masks and crops; `load_cropped_mask` returns a mask in the frame of its crop), `transforms.py` (augmentation strategies; `domain` is used for training), `dataset.py` (`make_loaders`: split from `sessions.csv` or `specimens.csv`, class weights from the training split) |
| [`model/`](model/) | `architecture.py` (MeatGuard-S, 1.14 M parameters), `teacher.py` (ImageNet teachers `efficientnet_b0`, `convnext_tiny`, `swin_t`, `resnet50`; baselines `mobilenet_v3_small`, `shufflenet_v2_x1_0` and the pretrained hybrids MobileViT-XXS and EdgeNeXt-XXS; `load_teacher`), `distillation.py` (KD and feature-alignment losses), `kd_trainer.py` (`KDTrainer`), `compression.py` (`MeatGuardPruner`: dependency-aware L1 channel pruning with Torch-Pruning), `trainer.py` (simple supervised trainer, not used by the pipeline) |
| [`xai/`](xai/) | `gradcam.py`, `occlusion.py`, `shap_module.py` (GradientExplainer averaged over SLIC superpixels), `faithfulness.py` (deletion / insertion curves and AUC, random-order baseline, meat share, cascading randomisation check) |
| [`stats/`](stats/) | `cluster.py`: group bootstrap over specimen groups, cluster-adjusted McNemar test, seed summaries, Wilson interval, κ |
| [`utils/`](utils/) | `metrics.py` (accuracy, macro-F1, spoiled recall, ROC-AUC, bootstrap CIs, McNemar test), `export.py` (ONNX and full-integer INT8 TFLite export; `tflite_predict`), `config_manager.py`, `viz_manager.py` |
| [`viz/`](viz/) | paper figures: `pipeline_figure.py`, `flowcharts.py` (Figure 1, `overview`), `arch_figure.py`, `specimen_pairs_figure.py`, `mask_area_figure.py`, `xai_measures_figure.py`, `xai_errors_figure.py`, `confusion_figure.py`, `training_curves_figure.py`; `style.py` (shared style of the revision figures) |
| [`dashboard/`](dashboard/) | Streamlit research dashboard |

## Usage from Python

```python
from src.data.dataset import make_loaders
from src.model.architecture import MeatGuardS
from src.train_student import load_student

train_loader, val_loader, test_loader, class_weights = make_loaders(
    "data/processed/full/crops", strategy="domain",
    split_file="runs/specimen_check/specimens.csv")                 # specimen-level split ("auto": sessions.csv)
model = MeatGuardS(num_classes=2)
pruned = load_student("runs_specimen/seed_42/student/pruned/best_model.pt")   # whole pruned module
```

Class indices: `Fresh_CowMeat = 0`, `Spoiled_CowMeat = 1` (spoiled is the positive class). Inputs are 224 × 224 RGB
normalised with the ImageNet mean and standard deviation.

## Dependencies

See [`requirements.txt`](../requirements.txt). Figures use a separate environment (`.venv-viz`, with VisualTorch).
