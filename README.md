# OMNI-HER2

OMNI-HER2 (Omni-comprehensive Multimodal Network Infrastructure for HER2 Classification) is a research framework for HER2 assessment in breast cancer. **Task 1** addresses four-category HER2 immunohistochemistry (IHC) scoring on whole-slide images (WSIs). **Task 2** predicts fluorescence in situ hybridisation (FISH)–defined ERBB2 amplification in HER2 IHC 2+ cases using paired WSIs and pretreatment dynamic contrast-enhanced MRI (DCE-MRI).

This repository provides model training and inference code, Task 2 feature extraction, external evaluation, and visualisation. 

## Installation

Use Python 3.10 or later and run the commands from the repository root.

```bash
python -m pip install -r requirements.txt
```

For WSI feature extraction, install CONCH with `python -m pip install 'git+https://github.com/mahmoodlab/CONCH.git'` and obtain the CONCH v1 checkpoint. For MRI feature extraction, obtain the Triad PlainConvUNet-SimMIM checkpoint. [CONCH](https://github.com/mahmoodlab/CONCH) · [CONCH weights](https://huggingface.co/MahmoodLab/CONCH) · [Triad code and weights](https://github.com/wangshansong1/Triad)

## Task 1 — HER2 IHC scoring components

| Component | Implementation |
| --- | --- |
| On-slide control detection | [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) |
| Tumour-cell detection and staining classification | [HER2CSRNet](task1/ihc_her2/model.py) |
| Tumour-region segmentation | PIDNet-S, configured in [pidnet_custom_ohem2.yaml](task1/ihc_tumor/pidnet_custom_ohem2.yaml). [Upstream PIDNet](https://github.com/XuJiacong/PIDNet) · [MIT licence](task1/ihc_tumor/LICENSE) |

Use separate training and validation CSV manifests with image and annotation paths. Relative paths resolve from the CSV directory by default. HER2CSRNet expects 1024 × 1024 patches by default and trusted pickle annotations containing `(x, y)` centres under `negative`, `positive1`, `positive2`, and `positive3`. PIDNet-S uses `image_path,anno_path` columns and aligned class-ID masks with `0` for background, `1` for invasive carcinoma, `2` for carcinoma in situ, and `255` for ignored pixels.

```bash
python -m task1.ihc_her2.train --train-csv her2_train.csv --val-csv her2_val.csv
python -m task1.ihc_her2.infer --image roi.png \
  --checkpoint runs/ihc_her2/best_macro_f1.pth --output runs/ihc_her2/cells.csv

python -m task1.ihc_tumor.train --train-csv tumour_train.csv --val-csv tumour_val.csv
python -m task1.ihc_tumor.infer --image roi.png \
  --checkpoint runs/ihc_tumor/best.pt --output runs/ihc_tumor/tumour_mask.png
```

Cell detection selects the checkpoint by validation macro F1 and returns cell centres in image coordinates. Segmentation selects the checkpoint by validation mean IoU and returns a class-ID mask at the input resolution.

## Task 2 — ERBB2 amplification prediction

### Feature extraction

- **WSI.** OpenSlide identifies IHC tissue foreground, then samples non-overlapping 448 × 448 patches at 1.0 µm/pixel. CONCH generates a 512-dimensional embedding per patch, stored with its level-zero coordinates. Optional `--control-boxes` accepts a CSV with `x1,y1,x2,y2` columns.
- **DCE-MRI.** Selects the phase closest to 90 seconds after contrast injection. The breast ROI is localised automatically or supplied with `--mask` on the selected phase's native grid. ROI-weighted pooling across six Triad stages produces a 1120-dimensional feature vector. The phase CSV contains `path,seconds_after_injection`, with an optional zero-based `frame` for 4D NIfTI. The extractor also accepts DICOM or a preselected 3D NIfTI phase.

```bash
python -m task2.extract_ihc --slide slide.svs --checkpoint conch.bin --output ihc.npz
python -m task2.extract_mri --phase-manifest phases.csv \
  --checkpoint Triad-PlainConvUNet-SimMIM.pth --output mri.npz --cam-input mri_cam.npz
```

### Training, external evaluation, and visualisation


`--mode all` trains the WSI (`ihc_only`), MRI (`mri_only`), and Multimodality (`fusion`) models. The best checkpoint for each model is selected by internal validation ROC AUC and stores the threshold that maximises Youden's index on the internal validation set. External evaluation applies this threshold to compute classification metrics and exports case-level probabilities and metrics for the full test set and each cohort.

```bash
python -m task2.train --train train.csv --val val.csv --mode all
python -m task2.evaluate --manifest external.csv --checkpoint runs/task2/fusion/best_model.pt \
  --output runs/task2/external_fusion

python -m task2.visualize_fusion --checkpoint runs/task2/fusion/best_model.pt \
  --slide slide.svs --ihc-features ihc.npz --mri-input mri_cam.npz \
  --triad-checkpoint Triad-PlainConvUNet-SimMIM.pth --stages 1 \
  --output runs/task2/visualize_fusion
```

Visualisation exports a gated MIL attention map for the WSI and 3D Grad-CAM for MRI. The example uses the first Triad encoder stage, as in the manuscript.
