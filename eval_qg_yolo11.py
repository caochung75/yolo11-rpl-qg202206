import argparse
from pathlib import Path
import random
from typing import Dict, List, Tuple

import numpy as np
import torch
from tqdm import tqdm
import pandas as pd

from ultralytics import YOLO

from qg_dataset import (
    load_classes,
    QGPascalVOCDataset,
)


def build_val_dataset(
    img_root: Path,
    ann_root: Path,
    cls_file: Path,
    img_size: int = 640,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[str], QGPascalVOCDataset]:
    """
    Tạo val_dataset giống logic train (random split).
    Nếu muốn cố định split, có thể lưu danh sách file vào 1 txt riêng.
    """
    class_names, class_to_id = load_classes(cls_file)

    all_imgs = sorted(list(img_root.glob("*.jpg")) + list(img_root.glob("*.JPG")))
    print("Total image files:", len(all_imgs))

    random.seed(seed)
    random.shuffle(all_imgs)
    val_count = int(len(all_imgs) * val_ratio)
    val_imgs = all_imgs[:val_count]

    val_dataset = QGPascalVOCDataset(
        val_imgs,
        ann_root,
        class_to_id,
        num_classes=len(class_names),
        img_size=img_size,
    )

    return class_names, val_dataset


def compute_iou_xyxy(box1: np.ndarray, box2: np.ndarray) -> float:
    """
    IoU giữa 2 box [xmin,ymin,xmax,ymax] (numpy 1D).
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h

    area1 = max(0.0, (box1[2] - box1[0])) * max(0.0, (box1[3] - box1[1]))
    area2 = max(0.0, (box2[2] - box2[0])) * max(0.0, (box2[3] - box2[1]))

    union = area1 + area2 - inter
    if union <= 0:
        return 0.0
    return inter / union


def voc_ap(rec: np.ndarray, prec: np.ndarray) -> float:
    """
    Tính AP theo VOC-style (area dưới đường P-R).
    """
    rec = rec.copy()
    prec = prec.copy()

    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))

    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])

    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])
    return ap


@torch.no_grad()
def evaluate_map50(
    yolo_model: YOLO,
    dataset: QGPascalVOCDataset,
    device: torch.device,
    conf_thres: float = 0.25,
    iou_thres: float = 0.5,
) -> Tuple[Dict[int, float], float, float, float, int, int, int]:
    """
    Đánh giá mAP@0.5, Precision, Recall trên dataset.
    Trả về:
      aps: dict lớp -> AP
      map50: mAP@0.5
      prec: overall precision
      rec:  overall recall
      total_gt, total_tp, total_fp
    """
    num_classes = dataset.class_freq.shape[0]

    gt_counter = {c: 0 for c in range(num_classes)}
    pred_scores = {c: [] for c in range(num_classes)}
    pred_matches = {c: [] for c in range(num_classes)}

    total_gt = 0
    total_tp = 0
    total_fp = 0

    yolo_model.model.to(device)
    yolo_model.model.eval()

    for img_tensor, target in tqdm(dataset, desc="Eval mAP@0.5"):
        img = img_tensor.unsqueeze(0).to(device)
        gt_boxes = target["boxes"].numpy()
        gt_labels = target["labels"].numpy()

        for lb in gt_labels:
            gt_counter[int(lb)] += 1
            total_gt += 1

        results = yolo_model(img, verbose=False)
        res = results[0]

        if res.boxes is None or res.boxes.shape[0] == 0:
            continue

        pred_boxes = res.boxes.xyxy.cpu().numpy()
        pred_scores_img = res.boxes.conf.cpu().numpy()
        pred_labels = res.boxes.cls.cpu().numpy().astype(int)

        keep = pred_scores_img >= conf_thres
        pred_boxes = pred_boxes[keep]
        pred_scores_img = pred_scores_img[keep]
        pred_labels = pred_labels[keep]

        if pred_boxes.shape[0] == 0:
            continue

        for c in range(num_classes):
            gt_mask = (gt_labels == c)
            gt_boxes_c = gt_boxes[gt_mask]
            pred_mask = (pred_labels == c)
            det_boxes_c = pred_boxes[pred_mask]
            det_scores_c = pred_scores_img[pred_mask]

            if det_boxes_c.shape[0] == 0:
                continue

            if gt_boxes_c.shape[0] == 0:
                for s in det_scores_c:
                    pred_scores[c].append(float(s))
                    pred_matches[c].append(0)
                    total_fp += 1
                continue

            order = np.argsort(-det_scores_c)
            det_boxes_c = det_boxes_c[order]
            det_scores_c = det_scores_c[order]

            matched_gt = np.zeros(gt_boxes_c.shape[0], dtype=bool)

            for db, s in zip(det_boxes_c, det_scores_c):
                ious = np.array([compute_iou_xyxy(db, gtb) for gtb in gt_boxes_c])
                max_iou_idx = int(np.argmax(ious))
                max_iou = ious[max_iou_idx]
                if max_iou >= iou_thres and not matched_gt[max_iou_idx]:
                    pred_scores[c].append(float(s))
                    pred_matches[c].append(1)
                    matched_gt[max_iou_idx] = True
                    total_tp += 1
                else:
                    pred_scores[c].append(float(s))
                    pred_matches[c].append(0)
                    total_fp += 1

    aps = {}
    for c in range(num_classes):
        scores_c = np.array(pred_scores[c])
        matches_c = np.array(pred_matches[c])

        if gt_counter[c] == 0:
            aps[c] = float("nan")
            continue

        if scores_c.shape[0] == 0:
            aps[c] = 0.0
            continue

        order = np.argsort(-scores_c)
        scores_c = scores_c[order]
        matches_c = matches_c[order]

        tp_cum = np.cumsum(matches_c)
        fp_cum = np.cumsum(1 - matches_c)

        rec = tp_cum / float(gt_counter[c])
        prec = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)

        ap_c = voc_ap(rec, prec)
        aps[c] = ap_c

    valid_aps = [v for k, v in aps.items() if not np.isnan(v)]
    map50 = float(np.mean(valid_aps)) if len(valid_aps) > 0 else 0.0

    overall_prec = total_tp / float(total_tp + total_fp + 1e-9)
    overall_rec = total_tp / float(total_gt + 1e-9)

    return aps, map50, overall_prec, overall_rec, total_gt, total_tp, total_fp


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate YOLO11s (baseline or RPL) on QG202206 dataset."
    )
    parser.add_argument(
        "--weights",
        type=str,
        required=True,
        help="Path to YOLO11 detection weights (.pth)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="base",
        choices=["base", "rpl"],
        help="Evaluation mode: 'base' or 'rpl' (chỉ khác ở việc đặt tên)",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default="data/qg202206/labeled_data",
        help="Root folder of QG202206 labeled_data.",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=640,
        help="Input image size used in training.",
    )
    parser.add_argument(
        "--conf-thres",
        type=float,
        default=0.25,
        help="Confidence threshold for predictions.",
    )
    parser.add_argument(
        "--iou-thres",
        type=float,
        default=0.5,
        help="IoU threshold for TP matching.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Validation ratio (should match training).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for splitting.",
    )
    parser.add_argument(
        "--out-csv",
        type=str,
        default="",
        help="Optional path to CSV file for saving metrics.",
    )

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    data_root = Path(args.data_root)
    img_root = data_root / "image"
    ann_root = data_root / "anotation"
    cls_file = data_root / "predefined_classes.txt"

    class_names, val_dataset = build_val_dataset(
        img_root,
        ann_root,
        cls_file,
        img_size=args.img_size,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    yolo = YOLO("yolo11s.pt")
    state = torch.load(args.weights, map_location=device)
    yolo.model.load_state_dict(state, strict=False)
    yolo.model.to(device)
    yolo.model.eval()
    yolo.model.names = {i: n for i, n in enumerate(class_names)}

    (
        aps,
        map50,
        prec,
        rec,
        total_gt,
        total_tp,
        total_fp,
    ) = evaluate_map50(
        yolo,
        val_dataset,
        device,
        conf_thres=args.conf_thres,
        iou_thres=args.iou_thres,
    )

    print("\n=== Evaluation result ===")
    print("Mode:", args.mode)
    print(f"Total GT boxes: {total_gt}")
    print(f"Total TP: {total_tp}, Total FP: {total_fp}")
    print(f"Overall Precision@0.5: {prec:.4f}")
    print(f"Overall Recall@0.5:    {rec:.4f}")
    print(f"mAP@0.5:                {map50:.4f}")

    print("\nPer-class AP@0.5:")
    rows = []
    for i, name in enumerate(class_names):
        ap_i = aps.get(i, float("nan"))
        if np.isnan(ap_i):
            print(f"  {i:2d} ({name}): AP=  N/A (no GT)")
        else:
            print(f"  {i:2d} ({name}): AP={ap_i:.4f}")
        rows.append(
            {
                "class_id": i,
                "class_name": name,
                "AP@0.5": ap_i,
            }
        )

    df_ap = pd.DataFrame(rows)
    df_summary = pd.DataFrame(
        [
            {
                "mode": args.mode,
                "weights": args.weights,
                "mAP50": map50,
                "precision@0.5": prec,
                "recall@0.5": rec,
                "total_gt": total_gt,
                "total_tp": total_tp,
                "total_fp": total_fp,
            }
        ]
    )

    if args.out_csv:
        out_path = Path(args.out_csv)
        out_dir = out_path.parent
        out_dir.mkdir(parents=True, exist_ok=True)

        df_ap.to_csv(out_dir / f"{out_path.stem}_ap_per_class.csv", index=False)
        df_summary.to_csv(out_dir / f"{out_path.stem}_summary.csv", index=False)
        print(
            f"\nSaved per-class AP to {out_dir / (out_path.stem + '_ap_per_class.csv')}"
        )
        print(
            f"Saved summary metrics to {out_dir / (out_path.stem + '_summary.csv')}"
        )


if __name__ == "__main__":
    main()
