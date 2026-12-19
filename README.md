# Leakage-free lesion-level benchmark for dermoscopic skin lesion analysis

Code, data split and results for the manuscript
**"Lesion-Level Leakage-Free Benchmarking of Single-Task and Multi-Task Deep Networks for Classification, Segmentation and Localization of Dermoscopic Skin Lesions"** (under review).

## Why lesion-level splits

HAM10000 has 10,015 images of only 7,470 lesions. With a class-stratified image-level 85/15 split, **40.4%** of test images have an image of the same lesion in the training set (**72.1%** for melanoma). This repository provides a split in which no lesion crosses partitions, and benchmarks six networks on it.

```
python scripts/leakage_audit.py HAM10000_metadata.csv
```

## The split

`data/lesion_level_split.csv` covers all 10,015 HAM10000 images.

| Column | Meaning |
| --- | --- |
| `image_id` | HAM10000 image id (`ISIC_xxxxxxx`) |
| `lesion_id` | HAM10000 lesion id; all images of one lesion share it |
| `class_label` | AKIEC, BCC, BKL, DF, MEL, NV, VASC |
| `split` | `train` / `validation` (together: the 8,508-image development pool) or `test` (1,507 images, held out) |

Five-fold cross-validation is run on the development pool with `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`, stratified by class and grouped by `lesion_id`. The test set is used only for final evaluation.

## Networks

| Network | Params | Outputs | File |
| --- | --- | --- | --- |
| ResNet-50 | 23.5 M | class | `scripts/train_baselines.py` (`BASELINE="resnet50_cls"`) |
| EfficientNet-B3 | 10.7 M | class | `scripts/train_baselines.py` (`"effb3_cls"`) |
| Swin-T | 27.5 M | class | `scripts/train_baselines.py` (`"swint_cls"`) |
| Attention U-Net (EfficientNet-B3 encoder) | 12.7 M | mask, box from mask | `scripts/train_baselines.py` (`"unet_seg"`) |
| SGA-Net (EfficientNet-B4 + Swin-T, cross-attention) | 49.6 M | class, mask, box | `scripts/train_baselines.py` (`"sganet_mtl"`) |
| MGA-Net (mask-guided attention, uncertainty-weighted loss) | 15.9 M | class, mask, box | `src/mga_net.py`, `scripts/train_cv.py` |

All networks use the same folds, augmentation, AdamW (lr 1e-4, weight decay 1e-4), batch 32, cosine schedule, at most 20 epochs and early stopping with patience 5.

## Main results (5-fold CV, mean ± SD)

| Network | Macro-F1 | Balanced acc. | Dice | AP50 (head) | AP50 (box from mask) |
| --- | --- | --- | --- | --- | --- |
| ResNet-50 | 0.600 ± 0.045 | 0.592 | – | – | – |
| EfficientNet-B3 | 0.685 ± 0.043 | 0.668 | – | – | – |
| Swin-T | 0.729 ± 0.020 | 0.743 | – | – | – |
| Attention U-Net | – | – | 0.946 ± 0.002 | – | 0.987 ± 0.002 |
| SGA-Net | 0.760 ± 0.028 | 0.747 | 0.931 ± 0.003 | 0.871 ± 0.020 | – |
| MGA-Net | 0.709 ± 0.020 | 0.704 | 0.940 ± 0.002 | 0.948 ± 0.015 | 0.983 ± 0.002 |

External test of MGA-Net without retraining: PH2 Dice 0.888, melanoma AUC 0.906; BCN20000 seven-class macro-F1 0.404 (macro AUC 0.844). Per-fold and test-set numbers for every run are in `results/`.

## Repository layout

```
src/            MGA-Net model, dataset/augmentation, multi-task loss
scripts/        leakage audit, training (MGA-Net, ablations, baselines),
                fp32 re-evaluation, box-from-mask, external test, figures
kaggle_cells/   self-contained single-cell versions of every experiment,
                exactly as run on Kaggle (GPU T4)
data/           lesion-level split, BCN20000 label mapping
results/        cv_fold_results.csv, test_metrics.json, calibration.json per run
```

## Reproducing on Kaggle

Every experiment was run as a Kaggle notebook with a T4 GPU. The easiest route is `kaggle_cells/`:

1. Create a notebook with GPU T4 and add as inputs the HAM10000 images and lesion masks (folder `full_segmentation/images` and `full_segmentation/masks`) and `data/lesion_level_split.csv` (the scripts look for a file named `manifest_v3.csv`; rename it or adjust the glob in the loader).
2. Cell 1: `!pip install -q timm`
3. Cell 2: paste one file from `kaggle_cells/`, for example `baseline_swint_cls_ONE_CELL.py`.
4. Run with *Save Version → Save & Run All*. Results are written to `/kaggle/working/run_*`.

Evaluation and external-test cells additionally need the trained fold checkpoints (`fold*_best.pth`) from a training run as input. External test data: BCN20000 (ISIC Archive) and PH2 (Hospital Pedro Hispano).

## Data and licences

This repository does not redistribute images. HAM10000 (images, metadata, lesion masks), BCN20000 and PH2 must be obtained from their providers under their own licences, which restrict commercial use. `data/lesion_level_split.csv` is derived from the HAM10000 metadata and is shared under the same terms as that metadata. Code is MIT-licensed.

## Citation

Citation details will be added on publication.
