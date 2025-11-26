# YOLO11s + Residual Pattern Learning (RPL) on QG202206 Custom Dataset

This repository contains the source code used to train and evaluate **YOLO11s with Residual Pattern Learning (RPL)**
and the **YOLO11s baseline** on a custom Pascal VOC–style dataset (QG202206, ≈3.1k images).

The code is designed to be:

- **Reproducible**: self-contained training and evaluation scripts.
- **Transparent**: explicit separation between baseline and RPL variants.
- **Easy to port**: works on Kaggle, local GPU machines, or other cloud environments.

> **Note:** The QG202206 dataset itself is **not** included in this repository due to privacy/size constraints.
> Only the code and interfaces to the dataset are provided.

---

## 1. Repository Structure

```text
yolo11_rpl_qg202206/
│
├── qg_dataset.py              # Pascal VOC–style dataset loader for QG202206
├── rpl_module.py              # RPL modules (RPLNet, RPLPrototype, losses)
├── train_yolo11_rpl.py        # Train YOLO11s + RPL on QG202206
├── train_yolo11_base.py       # Train YOLO11s baseline (no RPL)
├── eval_qg_yolo11.py          # mAP@0.5 / Precision / Recall evaluation
├── requirements.txt           # Python dependencies
├── README.md                  # This file
├── CITATION.cff               # Citation metadata for this code
├── CHANGELOG.md               # Release history
│
├── scripts/
│   ├── setup.sh               # Create virtual environment & install dependencies
│   ├── train_rpl.sh           # Train YOLO11s + RPL
│   ├── train_base.sh          # Train YOLO11s baseline
│   └── eval.sh                # Evaluate a given weights file
│
└── notebooks/                 # Clean demonstration notebooks (optional)
    ├── train_yolo11_rpl_demo.ipynb
    ├── train_yolo11_base_demo.ipynb
    └── eval_demo.ipynb
```

---

## 2. Dataset: QG202206 (Pascal VOC–style)

The experiments assume a dataset organized as:

```text
data/qg202206/labeled_data/
├── image/               # Input images (.jpg/.JPG)
├── anotation/           # Pascal VOC XML files (same stem as images)
└── predefined_classes.txt  # Class names, one per line
```

- Each `image/*.jpg` (or `.JPG`) has a corresponding `anotation/<stem>.xml` in standard Pascal VOC format.
- `predefined_classes.txt` lists all class names used in the dataset:

  ```text
  class_1
  class_2
  ...
  class_N
  ```

The loader `QGPascalVOCDataset` in `qg_dataset.py`:

- Filters out images that cannot be read or have invalid bounding boxes.
- Computes per-class frequency statistics `class_freq` for analysis and possible balancing.
- Returns images resized to 640×640 (default) and normalized to [0, 1].

---

## 3. Models

### 3.1. YOLO11s Baseline

- Backbone & head: **Ultralytics YOLO11s** (`yolo11s.pt`) pretrained on COCO.
- Fine-tuned on the QG202206 dataset using the standard Ultralytics v8-style detection loss
  (`v8DetectionLoss`) with minor hyperparameter patching to ensure compatibility.

Training script: `train_yolo11_base.py`  
Best checkpoint: `checkpoints/best_det_qg11s_base.pth` (created after training).

### 3.2. YOLO11s + RPL

The RPL variant extends the baseline detector with:

- A **lightweight CNN branch** (`RPLNet`) that predicts:
  - A feature map \( R \in \mathbb{R}^{B \times C \times H' \times W'} \)
  - A saliency map \( S \in \mathbb{R}^{B \times 1 \times H' \times W'} \)
- A **class-wise prototype memory** (`RPLPrototype`) with learnable prototypes per class in latent space.
- Additional loss terms:
  - **Saliency loss**: encourages saliency to focus on regions related to target objects and potential residual patterns.
  - **Prototype loss**: measures the distance between residual features and learned class prototypes.

Training script: `train_yolo11_rpl.py`  
Best checkpoints:

- `checkpoints/best_det_qg11s_rpl.pth` — YOLO11s detection weights
- `checkpoints/best_rpl_qg11s.pth`    — RPL branch (`RPLNet`, `RPLPrototype`)

---

## 4. Installation

### 4.1. Using `requirements.txt`

```bash
pip install -r requirements.txt
```

### 4.2. Using the helper script

```bash
chmod +x scripts/setup.sh
./scripts/setup.sh
```

This will create a virtual environment (optional) and install dependencies.

---

## 5. Training

### 5.1. Training YOLO11s Baseline

```bash
python train_yolo11_base.py
```

or using the helper script:

```bash
chmod +x scripts/train_base.sh
./scripts/train_base.sh
```

Outputs:

- `checkpoints/best_det_qg11s_base.pth`
- `checkpoints/history_yolo11s_base.csv`

### 5.2. Training YOLO11s + RPL

```bash
python train_yolo11_rpl.py
```

or using the helper script:

```bash
chmod +x scripts/train_rpl.sh
./scripts/train_rpl.sh
```

Outputs:

- `checkpoints/best_det_qg11s_rpl.pth`
- `checkpoints/best_rpl_qg11s.pth`
- `checkpoints/history_yolo11s_rpl.csv`

> **Note:** In the provided `train_yolo11_rpl.py`, the **core logic to build
> `gt_sal_mask` and `feat_per_box` has been marked as `TODO`. In your Kaggle
> notebook, you should copy the exact implementation you used into these
> sections to faithfully reproduce your experiments.

---

## 6. Evaluation (mAP@0.5, Precision, Recall)

The script `eval_qg_yolo11.py` evaluates any YOLO11s-style detector (baseline or RPL variant)
on the QG202206 validation set.

Examples:

```bash
# Baseline
python eval_qg_yolo11.py         --weights checkpoints/best_det_qg11s_base.pth         --mode base         --out-csv outputs/metrics_base.csv

# RPL
python eval_qg_yolo11.py         --weights checkpoints/best_det_qg11s_rpl.pth         --mode rpl         --out-csv outputs/metrics_rpl.csv
```

The script prints:

- Overall Precision@0.5
- Overall Recall@0.5
- mAP@0.5
- Per-class AP@0.5

And, if `--out-csv` is provided, writes:

- `<stem>_ap_per_class.csv` — AP@0.5 per class
- `<stem>_summary.csv`      — global summary metrics

---

## 7. Simple Architecture Sketch (ASCII)

### 7.1. Baseline YOLO11s

```text
Input Image (640x640x3)
        │
      [Backbone: CSP/Conv blocks]
        │
      [Neck: FPN/PAN]
        │
      [Head: Detect]  →  {bboxes, scores, classes}
```

### 7.2. YOLO11s + RPL

```text
             ┌─────────────────────── YOLO11s Detector (baseline) ────────────────────────┐
             │                                                                            │
Input Image ─┼─────────→  Backbone + Neck + Head  →  Detection Loss (v8DetectionLoss)     │
             │                                                                            │
             └────────→  RPLNet (light CNN) → feat (B,C,H',W'), sal (B,1,H',W') ──┐
                                                                                   │
                                                                 ┌─────────────────┴─────────────────┐
                                                                 │                                   │
                                                            Saliency Loss                      Prototype Loss
                                                                BCE                         distance(feat_per_box,
                                                                                                   prototype[class])
```

The final training loss is a weighted sum:

\[
  \mathcal{L}_\text{total}
  = \mathcal{L}_\text{det}
  + \lambda_\text{sal} \mathcal{L}_\text{sal}
  + \lambda_\text{proto} \mathcal{L}_\text{proto}.
\]

---

## 8. Notebooks

The `notebooks/` directory (skeletons included) is intended for demonstration and for mirroring
your original Kaggle experiments. You can drop your cleaned Kaggle notebook here, or adapt
the provided demo notebooks.

Suggested content:

- `train_yolo11_rpl_demo.ipynb` — step-by-step RPL training.
- `train_yolo11_base_demo.ipynb` — step-by-step baseline training.
- `eval_demo.ipynb` — computation and visualization of mAP/PR curves.

---

## 9. Reproducibility Notes

- Make sure the Ultralytics version matches `requirements.txt` (e.g. `ultralytics==8.3.0`).
- Confirm that the dataset split logic (train/val) matches what was used in the paper
  (seed, ratio, etc.).
- Copy any **custom RPL logic** (e.g., construction of `gt_sal_mask` and sampling of
  residual features per box) directly from your Kaggle experiment into `train_yolo11_rpl.py`.

---

## 10. Citation

If you use this code in your work, please cite the repository (see `CITATION.cff`):

```bibtex
@misc{yolo11rpl_qg202206,
  author       = {Cao, Chung},
  title        = {YOLO11s + Residual Pattern Learning on QG202206 Custom Dataset},
  year         = {2025},
  howpublished = {GitHub repository},
  note         = {Code release for YOLO11s-RPL experiments on a custom VOC-style dataset.}
}
```

---

## 11. License

This repository is intended for **research and academic purposes**.
Please check the license and terms of use for Ultralytics YOLO and your dataset
before redistributing any part of the code or trained models.
