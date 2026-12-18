# MeatGuard II
### Specimen-level validation of smartphone-based freshness classification of cow meat

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](requirements.txt)
[![Framework: PyTorch](https://img.shields.io/badge/Framework-PyTorch_2.x-orange)](https://pytorch.org)
[![Mobile: Android](https://img.shields.io/badge/Mobile-Android_(Kotlin,_TFLite)-3DDC84)](mobile_app/README.md)
[![Status: Under review](https://img.shields.io/badge/Status-Under_review-lightgrey)]()
[![Journal: Food Analytical Methods](https://img.shields.io/badge/Journal-Food_Analytical_Methods-8A2BE2)]()

---

## Table of Contents

- [Overview](#overview)
- [Framework of the study](#framework-workflow-of-the-study)
- [Installation](#installation)
- [Running the experiments](#running-the-experiments)
- [Dataset](#dataset)
- [Model](#model)
- [Results](#results)
- [Project Structure](#project-structure)
- [License](#license)

---

## Overview

**MeatGuard II** is the second project in the MeatScan research programme. It re-examines image-based freshness
classification of cow meat under an evaluation protocol that keeps every piece of meat in one partition only, and
builds a lightweight, explainable classifier that runs offline on **Android smartphones**.

### Key Contributions

| Contribution | Description |
|---|---|
| **Specimen-level evaluation protocol** | MeatScan contains many images of the same piece of meat. Near-duplicate frames are grouped into capture sessions by perceptual hashing; sessions showing the same piece of meat are then linked into specimen groups by DINOv2 retrieval and AKAZE + RANSAC geometric verification, and whole groups are assigned to train / validation / test. The matching is validated with a cross-class control, synthetic re-photographs and a threshold sweep. Backgrounds are removed by cropping each image to its meat region (Grounding DINO + SAM 2.1). |
| **Controlled comparison of compact models** | ImageNet-pretrained lightweight networks and MeatGuard-S, a convolution–transformer hybrid (1.14 M parameters) distilled from a ResNet-50 teacher, structurally pruned (0.85 M parameters) and quantised for TensorFlow Lite. Every model is trained with five seeds; confidence intervals and paired tests resample specimen groups. |
| **Measured explanations** | Grad-CAM, occlusion and SHAP, scored by deletion / insertion AUC against random and alternative baselines, by the share of attribution on the meat and by a weight-randomisation check, with specimen-clustered uncertainty. A shape-cue intervention test shows that the models use the extent of the meat in the frame. |
| **On-device deployment** | Offline Android app with the mixed-precision INT8 model (0.95 MB); the app's preprocessing reproduces the Python pipeline, and its predicted labels agree on all 1,578 test images. |

---

## Framework (Workflow) of the study

```mermaid
flowchart TD
    subgraph "1 · Data protocol"
        A[MeatScan images] --> B[Capture sessions: dHash + union-find]
        B --> S[Specimen groups: DINOv2 candidates + AKAZE/RANSAC verification]
        S --> C[Specimen-level train / val / test split]
        A --> D[Meat crop: Grounding DINO + SAM 2.1]
    end
    subgraph "2 · Training (five seeds)"
        C --> E[ImageNet teachers, selected on validation macro-F1]
        D --> E
        E --> F[Distil MeatGuard-S: CE + KL + feature alignment]
    end
    subgraph "3 · Compression and deployment"
        F --> G[Structured L1 channel pruning + fine-tuning]
        G --> H[ONNX to TensorFlow to INT8 TFLite, attention in float]
        H --> I[Offline Android app]
    end
    subgraph "4 · Evaluation on held-out test specimens"
        F --> J[Accuracy, macro-F1, spoiled recall, AUC; specimen-bootstrap CIs, clustered tests]
        G --> J
        H --> J
        G --> K[Grad-CAM / occlusion / SHAP: deletion, insertion, meat share, randomisation check]
    end
```

---

## Installation

### Prerequisites
- Python 3.9 or later
- PyTorch 2.x
- CUDA-capable GPU (recommended for training; Google Colab notebooks are provided)
- Android SDK / Gradle and an Android device for the app (see [mobile_app/README.md](mobile_app/README.md))

### Setup

```bash
git clone https://github.com/Berchie-Sam/MeatGuard_II.git
cd MeatGuard_II

python -m venv .venv
source .venv/bin/activate   # Linux/Mac
# .venv\Scripts\activate    # Windows

pip install -r requirements.txt
python -m pytest -q tests   # optional: unit tests
```

---

## Running the experiments

Step-by-step instructions, in order, for the Makefile, the Python scripts and the Colab notebooks:
[RUNBOOK.md](RUNBOOK.md). Sections 6 and 7 of the runbook cover the revision experiments (five seeds and the
additional analyses).

Each step is a script that writes its results under `runs/` (or `runs_specimen/` for the specimen-level split):
checkpoints, `history.csv`, and `summary.json` with the settings, model cost, metrics, GPU and software versions.
The notebooks in `notebooks/` drive the same scripts on Google Colab, with the codebase and the data on Google Drive.

### Data preparation (local, once)

Paths are relative to the repository root: raw images in `data/raw/MeatScan/`, prepared data in
`data/processed/full/` (both git-ignored). If your data live elsewhere, set the locations in
`configs/data/meatscan_crops.yaml`.

```bash
python -m src.data.sessions        --src data/raw/MeatScan --out data/processed/full/sessions.csv   # capture sessions
python -m src.data.segment_meat    --src data/raw/MeatScan --out data/processed/full               # masks/ masked/ crops/
python -m src.data.specimen_check  --data data/processed/full/crops --split-file data/processed/full/sessions.csv
python -m src.data.specimen_groups --data data/processed/full/crops \
    --split-file data/processed/full/sessions.csv --embeddings runs/specimen_check/embeddings.npz  # specimens.csv
```

`specimen_check` embeds every image with DINOv2 and measures how often the same piece of meat crosses the session
split; `specimen_groups` links sessions into specimen groups and writes the split used in the paper
(`specimens.csv`). `python -m src.data.match_validation` validates the matching (inlier distributions, ungated
matching, recall on synthetic re-photographs).

### Training and evaluation

| Step | Notebook | Command | Results |
|---|---|---|---|
| Teacher candidates and selection | `00_teacher_training` | `python -m src.train_teacher train --arch <arch> --data <crops>`, then `select` | `teacher/` |
| Baselines and no-KD ablation | `01_meatguard_training` | `python -m src.train_teacher train --arch mobilenet_v3_small --data <crops> --out <runs>/baselines`; `python -m src.train_student distill --no-kd --data <crops>` | `baselines/`, `student/scratch/` |
| Distillation, pruning, export | `02_distill_compress_export` | `python -m src.train_student distill --data <crops>`, then `compress`, then `export` | `student/distilled/`, `pruned/`, `export/` |
| Test evaluation of all models | `03_inference_and_xai` | `python -m src.evaluate --data <crops>` | `results/` |
| Evaluation of the explanations | `04_xai_faithfulness` | `python -m src.evaluate_xai --data <crops>` | `xai/` |
| Five training seeds | `05_multi_seed` | `make seeds`, then `make seeds-aggregate` | `runs_specimen/seed_<s>/`, `runs_specimen/R1/seeds/` |
| Revision experiments | `06_r1_gpu_experiments` | `python -m src.r1_gpu <subcommand>` (shape cue, explanation baselines, pruning sweep, random split, hybrids, ablations, split sweep, matching validation, tables) | `runs_specimen/R1/` |

Pass the specimen-level split with `--split-file <specimens.csv>`, or use `configs/config_r1.yaml`, which sets it.
Training runs are resumable, and every command has a `--smoke` option that runs three batches to check the setup.
Model selection uses validation data only. `python -m src.collect_results --runs <runs>` bundles all JSON and CSV
outputs (no weights) into `results_bundle.zip`.

### One command

`src/main.py` runs any step, or the whole pipeline, with the settings in `configs/config.yaml` (or
`configs/config_r1.yaml`); the `Makefile` wraps it and skips steps whose results already exist.

```bash
make                       # teacher -> baselines -> scratch -> distill -> compress -> export -> evaluate -> xai -> collect
make seeds                 # all steps for every seed of configs/config_r1.yaml (specimen-level split)
make seeds-aggregate       # Tables 5 and 6 over the seeds
make r1 TASK=shape-cue     # one revision experiment (src/r1_gpu.py); TASK=tables rebuilds their tables
make test                  # unit tests
make smoke                 # whole pipeline, three batches per step, results in runs_smoke/
make dry-run               # print the commands only
```

---

## Dataset

**MeatScan** (Gyening et al., *Data in Brief*, 2025): RGB smartphone images of fresh and spoiled cow meat from
markets, butcher shops and cold rooms in Kumasi, Ghana. Open access:
[Zenodo, doi:10.5281/zenodo.16764338](https://doi.org/10.5281/zenodo.16764338).

| Property | Value |
|---|---|
| Images used | 10,518 (5,627 fresh / 4,891 spoiled) |
| Capture sessions | 1,666 (linked near-duplicate frames) |
| Specimen groups | 196 (sessions showing the same piece of meat, linked at ≥ 20 verified inliers) |
| Specimen-level split | train 7,362 / validation 1,578 / test 1,578 images; 55 specimen groups in the test partition; stratified by class |
| Leakage check | no test image has a training match of 20 or more inliers; 20 test images (1.3%) keep a weak match of 15–19 inliers, without effect on the results |
| Model input | 224 × 224 crops of the meat region, background filled with the ImageNet mean colour |

Prepared data (`data/processed/full/`): `sessions.csv` (path, class, session, split), `masks/`, `masked/`, `crops/`
and `segmentation.csv`. The specimen-level split is `specimens.csv` (written by `src.data.specimen_groups`); its
`session` column holds the specimen group, so all training and evaluation code groups by specimen.

---

## Model

### MeatGuard-S Architecture

| Stage | Module | Output Size | Params (k) | MACs (M) |
|---|---|---|---|---|
| 1 | 3 × 3 conv, stride 2; depthwise-separable conv, stride 2 | 56 × 56 × 64 | 3.5 | 18.2 |
| 2 | 3 × inverted residual (expansion 2), first with stride 2 | 28 × 28 × 128 | 164.7 | 145.8 |
| 3 | 1 × 1 projection; 2 × 2 max pool; pre-norm transformer block (4 heads) | 14 × 14 × 256 | 559.6 | 148.1 |
| 4 | Inverted residual (expansion 2); squeeze-and-excitation; 2 × 2 max pool | 7 × 7 × 384 | 409.3 | 65.2 |
| Head | Global average pooling; dropout 0.3; linear | 2 | 0.8 | < 0.1 |
| **Total** | | | **1,137.9** | **377.3** |

MACs include the attention products. After 30% structured pruning: 0.85 M parameters and 0.24 GMACs (convolutional
and linear layers).

### Model Formats

| File | Written by | Use |
|---|---|---|
| `student/distilled/best.pt` | `train_student distill` | state dict of the distilled model (about 4.4 MB) |
| `student/pruned/best_model.pt` | `train_student compress` | whole pruned module, load with `torch.load(path, weights_only=False)` (about 3.3 MB) |
| `student/export/meatguard_s.onnx` | `train_student export` | portable FP32 model |
| `student/export/meatguard_s_int8.tflite` | `train_student export` | full-integer INT8 model (not deployed: lower spoiled-class recall) |
| `student/export/quant_variants/meatguard_s_int8_float_attn.tflite` | `quantize_variants` | deployed model: INT8 with the layer normalisations and attention softmax in float (0.95 MB) |

---

## Results

Test partition of the specimen-level split (1,578 images, 55 specimen groups). Mean ± standard deviation over five
training seeds (0, 1, 2, 3, 42), with a 95% interval from resampling the test specimen groups.

| Model | Parameters (M) | Macro-F1 | Spoiled recall |
|---|---|---|---|
| ResNet-50 (teacher) | 23.5 | 0.919 ± 0.019 [0.855, 0.955] | 0.907 |
| EfficientNet-B0 | 4.0 | 0.918 ± 0.017 [0.855, 0.955] | 0.903 |
| MobileNetV3-Small | 1.5 | 0.915 ± 0.014 [0.836, 0.959] | 0.896 |
| ShuffleNet V2 | 1.3 | 0.904 ± 0.003 [0.829, 0.948] | 0.889 |
| MeatGuard-S, without distillation | 1.14 | 0.868 ± 0.007 [0.775, 0.925] | 0.847 |
| MeatGuard-S, distilled | 1.14 | 0.864 ± 0.017 [0.758, 0.923] | 0.906 |
| MeatGuard-S, pruned and fine-tuned | 0.85 | 0.875 ± 0.014 [0.778, 0.926] | 0.849 |
| MeatGuard-S, full-integer INT8 | 0.85 | 0.847 ± 0.023 [0.729, 0.908] | 0.754 |

The deployed mixed-precision model (seed 42) reaches a test macro-F1 of 0.875. With seed 42, the pretrained
networks reach a test macro-F1 of 0.999 on a random image-level split and 0.994–0.996 on the capture-session split,
against 0.901–0.929 on the specimen-level split: most of the accuracy reported on random splits comes from the same
pieces of meat appearing in training and test.

| Result | File |
|---|---|
| Test metrics, CIs, cost and CPU latency per seed | `runs_specimen/seed_<s>/results/test_results.json` / `.csv`, `predictions.csv` |
| Tables 5 and 6 over seeds, variance decomposition | `runs_specimen/R1/seeds/` |
| Leakage diagnostics and macro-F1 under three splits | `runs_specimen/R1/leakage/` |
| Matching validation, threshold sweep, residual matches | `runs_specimen/R1/match_validation/`, `split_sweep/`, `residual_matches/` |
| Shape-cue test, recall by mask area | `runs_specimen/R1/shape_cue/`, `mask_area/` |
| Explanations: measures, baselines, clustered statistics | `runs_specimen/seed_42/xai/`, `R1/xai_fills/`, `R1/xai_stats/` |
| Compression steps, pruning sweep, ablations | `runs_specimen/R1/compression/`, `R1/ablations/` |
| On-device latency, memory and app–Python parity | measured in the Android app; `python -m src.app_parity compare` |

---

## Project Structure

```
MeatGuard_II/
├── configs/                 # config.yaml (step settings), config_r1.yaml (specimen split, seeds, revision runs)
├── src/                     # Core Python package (see src/README.md)
│   ├── data/                # Sessions, specimen groups and their validation, meat segmentation, loaders
│   ├── model/               # MeatGuard-S, teachers and baselines, distillation, pruning
│   ├── xai/                 # Grad-CAM, SHAP, occlusion, faithfulness measures
│   ├── stats/               # Specimen-clustered statistics (group bootstrap, clustered McNemar, seed summaries)
│   ├── utils/               # Metrics, export (ONNX / INT8 TFLite), config and plotting helpers
│   ├── viz/                 # Paper figures
│   ├── dashboard/           # Streamlit research dashboard
│   ├── train_teacher.py     # Teacher and baseline training, teacher selection
│   ├── train_student.py     # Distillation, pruning + fine-tuning, export
│   ├── quantize_variants.py # Quantisation diagnosis and mixed-precision variants
│   ├── evaluate.py          # Test evaluation of all models
│   ├── evaluate_xai.py      # Evaluation of the explanations
│   ├── aggregate_seeds.py   # Tables over the five seeds
│   ├── r1_gpu.py            # Runner for the revision experiments (r1_tables.py writes their tables)
│   ├── app_parity.py        # Parity between the Android app and Python
│   └── main.py              # Config-driven runner for all steps
├── notebooks/               # Colab notebooks 00-06 that drive the scripts above
├── tests/                   # Unit tests (python -m pytest -q tests)
├── runs*/                   # Results (git-ignored): checkpoints, histories, summaries
├── mobile_app/              # Android application (Kotlin, TensorFlow Lite)
├── Makefile                 # Pipeline targets (calls src/main.py)
├── RUNBOOK.md               # How to run the experiments, in order
└── requirements.txt         # Python dependencies
```

---

<!--
## Citation

If you use this work in your research, please cite (under review):

```bibtex
@article{meatguard2026,
  title={Specimen-level validation of smartphone-based freshness classification of cow meat},
  author={Appiahene, P. and Berchie, S. O. and Mettle, H. N.-A. and Gyening, R.-M. O. M. and Botchway, E.
          and Quayson, J. and Sarfo-Manu, P. and Dorwodoe, J. and Anin-Acquah, B. N. and Peprah, P. A.
          and Amoako, E. K.},
  journal={Food Analytical Methods},
  year={2026},
  note={Under review}
}
```

Also cite the MeatScan dataset:

```bibtex
@article{gyening2025meatscan,
  title={MeatScan: An image dataset for machine learning-based
         classification of fresh and spoiled cow meat},
  author={Gyening, R.-M. O. M. and Akoto, M. A. and Owusu-Agyemang, K.
          and Amoako-Banning, L. and Takyi, K. and Appiahene, P.},
  journal={Data in Brief},
  volume={62},
  pages={112045},
  year={2025},
  publisher={Elsevier}
}
```
-->
---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details. The MeatGuard model weights and TFLite exports are released open-source for immediate deployment by health authorities, in line with the open-source commitment of the research proposal.

---

## Responsible AI

This tool provides **AI-assisted guidance only**. Official food safety decisions must be made by qualified inspectors under applicable national law. The labels of MeatScan describe visual freshness, not microbiological or chemical spoilage, and the models were trained and tested on MeatScan images only; their behaviour with other cameras, lighting, markets and storage practices has not yet been evaluated.
