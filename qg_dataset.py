from pathlib import Path
from typing import List, Tuple, Dict, Any

import xml.etree.ElementTree as ET

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm


def load_classes(cls_file: Path) -> Tuple[List[str], Dict[str, int]]:
    """
    Đọc danh sách class từ file predefined_classes.txt.
    """
    with open(cls_file, "r", encoding="utf-8") as f:
        class_names = [line.strip() for line in f if line.strip()]
    class_to_id = {name: i for i, name in enumerate(class_names)}
    return class_names, class_to_id


def parse_voc_xml(xml_path: Path,
                  class_to_id: Dict[str, int]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Parse 1 file PascalVOC XML.
    Trả về:
      boxes: (N, 4) [xmin, ymin, xmax, ymax] (float32)
      labels: (N,) (int64) theo index trong class_to_id.
    """
    boxes = []
    labels = []
    tree = ET.parse(str(xml_path))
    root = tree.getroot()
    for obj in root.findall("object"):
        name = obj.find("name").text
        if name not in class_to_id:
            # Bỏ qua nhãn không nằm trong predefined_classes
            continue
        bnd = obj.find("bndbox")
        xmin = float(bnd.find("xmin").text)
        ymin = float(bnd.find("ymin").text)
        xmax = float(bnd.find("xmax").text)
        ymax = float(bnd.find("ymax").text)

        if xmax <= xmin or ymax <= ymin:
            continue

        boxes.append([xmin, ymin, xmax, ymax])
        labels.append(class_to_id[name])

    if len(boxes) == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)

    return np.array(boxes, dtype=np.float32), np.array(labels, dtype=np.int64)


class QGPascalVOCDataset(Dataset):
    """
    Dataset cho QG202206: ảnh + annotation Pascal VOC XML.
    """

    def __init__(
        self,
        img_paths: List[Path],
        ann_root: Path,
        class_to_id: Dict[str, int],
        num_classes: int,
        img_size: int = 640,
    ):
        self.img_size = img_size
        self.class_to_id = class_to_id
        self.num_classes = num_classes

        self.samples = []
        self.class_freq = np.zeros(num_classes, dtype=np.int64)

        for img_path in tqdm(img_paths, desc="Scanning dataset"):
            stem = img_path.stem
            xml_path = ann_root / f"{stem}.xml"
            if not xml_path.exists():
                continue

            img = cv2.imread(str(img_path))
            if img is None:
                print("[WARN] Cannot read image:", img_path)
                continue
            h, w = img.shape[:2]
            if h < 2 or w < 2:
                print("[WARN] Bad image size:", img_path, (w, h))
                continue

            boxes, labels = parse_voc_xml(xml_path, self.class_to_id)
            if boxes.shape[0] == 0:
                continue

            self.samples.append(
                {
                    "img_path": img_path,
                    "orig_size": (h, w),
                    "boxes": boxes,
                    "labels": labels,
                }
            )
            for lb in labels:
                self.class_freq[lb] += 1

        print("Total usable images:", len(self.samples))
        print("Class freq:", self.class_freq)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        item = self.samples[idx]
        img_path = item["img_path"]
        boxes = item["boxes"].copy()
        labels = item["labels"].copy()
        h0, w0 = item["orig_size"]

        img = cv2.imread(str(img_path))
        if img is None:
            raise RuntimeError(f"Cannot read image at {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        img_resized = cv2.resize(img, (self.img_size, self.img_size))
        scale_x = self.img_size / float(w0)
        scale_y = self.img_size / float(h0)

        boxes[:, [0, 2]] *= scale_x
        boxes[:, [1, 3]] *= scale_y

        img_tensor = (
            torch.from_numpy(img_resized).float().permute(2, 0, 1) / 255.0
        )
        boxes_tensor = torch.from_numpy(boxes).float()
        labels_tensor = torch.from_numpy(labels).long()

        target = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "img_size": (self.img_size, self.img_size),
        }
        return img_tensor, target


def qg_collate_fn(batch: List[Tuple[torch.Tensor, Dict[str, Any]]]):
    """
    Collate theo style Ultralytics v8.
    """
    imgs = []
    bboxes = []
    cls = []
    batch_idx = []

    for i, (img, tgt) in enumerate(batch):
        n = tgt["boxes"].shape[0]
        imgs.append(img)
        bboxes.append(tgt["boxes"])
        cls.append(tgt["labels"])
        batch_idx.append(torch.full((n,), i, dtype=torch.long))

    imgs = torch.stack(imgs, dim=0)
    bboxes = torch.cat(bboxes, dim=0)
    cls = torch.cat(cls, dim=0)
    batch_idx = torch.cat(batch_idx, dim=0)

    return {
        "img": imgs,        # (B,3,H,W)
        "bboxes": bboxes,   # (M,4)
        "cls": cls,         # (M,)
        "batch_idx": batch_idx,  # (M,)
    }
