# Changelog

All notable changes to this project will be documented in this file.

## [1.0.0] - 2025-11-27

- Initial public release of the repository.
- Added dataset loader (`qg_dataset.py`) for QG202206 (Pascal VOC–style).
- Implemented RPL modules (`rpl_module.py`) with `RPLNet` and `RPLPrototype`.
- Added training scripts:
  - `train_yolo11_base.py` for YOLO11s baseline.
  - `train_yolo11_rpl.py` for YOLO11s + RPL.
- Added evaluation script `eval_qg_yolo11.py` for mAP@0.5 / Precision / Recall.
- Added helper scripts in `scripts/` for setup, training, and evaluation.
- Added minimal demonstration notebooks in `notebooks/`.
- Added `CITATION.cff` and this `CHANGELOG.md`.
