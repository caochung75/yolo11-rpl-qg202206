from pathlib import Path
import random
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ultralytics import YOLO
from ultralytics.utils.loss import v8DetectionLoss

from qg_dataset import (
    load_classes,
    QGPascalVOCDataset,
    qg_collate_fn,
)


def build_dataloaders(
    img_root: Path,
    ann_root: Path,
    cls_file: Path,
    img_size: int = 640,
    batch_size: int = 8,
):
    """
    Tạo train/val dataset + dataloader từ cấu trúc:
      img_root: chứa ảnh .jpg/.JPG
      ann_root: chứa xml pascalVOC
      cls_file: file predefined_classes.txt
    """
    class_names, class_to_id = load_classes(cls_file)
    num_classes = len(class_names)

    all_imgs = sorted(list(img_root.glob("*.jpg")) + list(img_root.glob("*.JPG")))
    print("Total image files:", len(all_imgs))

    random.shuffle(all_imgs)
    val_ratio = 0.2
    val_count = int(len(all_imgs) * val_ratio)
    val_imgs = all_imgs[:val_count]
    train_imgs = all_imgs[val_count:]

    print("Train images:", len(train_imgs))
    print("Val images:", len(val_imgs))

    train_dataset = QGPascalVOCDataset(
        train_imgs, ann_root, class_to_id, num_classes, img_size
    )
    val_dataset = QGPascalVOCDataset(
        val_imgs, ann_root, class_to_id, num_classes, img_size
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=qg_collate_fn,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=qg_collate_fn,
        pin_memory=True,
    )
    return (
        class_names,
        train_dataset,
        val_dataset,
        train_loader,
        val_loader,
    )


def train_one_epoch_base(
    epoch,
    model_det,
    det_criterion,
    loader,
    optimizer,
    device,
):
    """
    Vòng train cho YOLO11s baseline.
    Có xử lý trường hợp det_loss không có grad (batch kỳ dị) -> skip.
    """
    model_det.train()
    running_det = 0.0
    steps = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch} [train_base]", leave=False)
    for batch in pbar:
        imgs = batch["img"].to(device)
        bboxes = batch["bboxes"].to(device)
        cls = batch["cls"].to(device)
        batch_idx = batch["batch_idx"].to(device)

        batch_yolo = {
            "img": imgs,
            "bboxes": bboxes,
            "cls": cls,
            "batch_idx": batch_idx,
        }

        preds = model_det(imgs)
        det_loss, _ = det_criterion(preds, batch_yolo)

        if not torch.is_tensor(det_loss):
            det_loss = torch.tensor(det_loss, device=device)

        if not det_loss.requires_grad:
            # Skip batch không sinh grad
            continue

        optimizer.zero_grad()
        det_loss.backward()
        optimizer.step()

        running_det += det_loss.item()
        steps += 1

        avg_det = running_det / max(steps, 1)
        pbar.set_postfix(det=f"{avg_det:.4f}")

    if steps == 0:
        print("[WARN] No batch with grad in train_one_epoch_base!")
        return 0.0

    return running_det / steps


@torch.no_grad()
def eval_one_epoch_base(
    epoch,
    model_det,
    det_criterion,
    loader,
    device,
):
    """
    Vòng evaluate cho YOLO11s baseline (chỉ det_loss).
    """
    model_det.eval()
    running_det = 0.0
    steps = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch} [val_base]", leave=False)
    for batch in pbar:
        imgs = batch["img"].to(device)
        bboxes = batch["bboxes"].to(device)
        cls = batch["cls"].to(device)
        batch_idx = batch["batch_idx"].to(device)

        batch_yolo = {
            "img": imgs,
            "bboxes": bboxes,
            "cls": cls,
            "batch_idx": batch_idx,
        }

        preds = model_det(imgs)
        det_loss, _ = det_criterion(preds, batch_yolo)

        running_det += det_loss.item()
        steps += 1

        avg_det = running_det / max(steps, 1)
        pbar.set_postfix(det=f"{avg_det:.4f}")

    if steps == 0:
        print("[WARN] No batch in eval_one_epoch_base!")
        return 0.0

    return running_det / steps


def main():
    # Bạn có thể set seed cố định cho reproducibility
    random.seed(42)
    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    img_root = Path("data/qg202206/labeled_data/image")
    ann_root = Path("data/qg202206/labeled_data/anotation")
    cls_file = Path("data/qg202206/labeled_data/predefined_classes.txt")

    (
        class_names,
        train_dataset,
        val_dataset,
        train_loader,
        val_loader,
    ) = build_dataloaders(img_root, ann_root, cls_file, img_size=640, batch_size=8)

    # Load YOLO11s pretrained COCO
    yolo_base = YOLO("yolo11s.pt")
    model_det_base = yolo_base.model.to(device)
    model_det_base.train()

    det_criterion_base = v8DetectionLoss(model_det_base)
    # Patch hyp nếu nó là dict
    if isinstance(det_criterion_base.hyp, dict):
        det_criterion_base.hyp = SimpleNamespace(**det_criterion_base.hyp)
        for k, v in dict(box=7.5, cls=0.5, dfl=1.5).items():
            if not hasattr(det_criterion_base.hyp, k):
                setattr(det_criterion_base.hyp, k, v)

    optimizer_base = torch.optim.AdamW(
        model_det_base.parameters(),
        lr=1e-4,
        weight_decay=1e-4,
    )
    scheduler_base = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer_base,
        T_max=25,
    )

    out_dir = Path("checkpoints")
    out_dir.mkdir(parents=True, exist_ok=True)
    best_weights_base_path = out_dir / "best_det_qg11s_base.pth"

    NUM_EPOCHS_BASE = 25
    best_val_loss_base = float("inf")
    history_base = []

    for epoch in range(1, NUM_EPOCHS_BASE + 1):
        det_tr = train_one_epoch_base(
            epoch,
            model_det_base,
            det_criterion_base,
            train_loader,
            optimizer_base,
            device,
        )

        det_val = eval_one_epoch_base(
            epoch,
            model_det_base,
            det_criterion_base,
            val_loader,
            device,
        )

        scheduler_base.step()

        print(f"[BASE] Epoch {epoch:02d}: train_det={det_tr:.4f}, val_det={det_val:.4f}")

        history_base.append(
            {
                "epoch": epoch,
                "det_tr": det_tr,
                "det_val": det_val,
            }
        )

        if det_val < best_val_loss_base:
            best_val_loss_base = det_val
            torch.save(model_det_base.state_dict(), best_weights_base_path)
            print(f"  >> Saved new best baseline weights to {best_weights_base_path}")

    # Lưu history ra CSV
    import pandas as pd

    df_hist = pd.DataFrame(history_base)
    df_hist.to_csv(out_dir / "history_yolo11s_base.csv", index=False)


if __name__ == "__main__":
    main()
